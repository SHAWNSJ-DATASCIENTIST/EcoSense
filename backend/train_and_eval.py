import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from env import (
    FEATURE_COLS,
    INTERVALS_MS,
    STRIDES,
    SensorSamplingEnv,
    prepare_dataset_splits,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data.txt"
MODEL_PATH = BACKEND_DIR / "rl_sampler_model"
BENCHMARKS_PATH = BACKEND_DIR / "benchmarks.json"
PLOT_PATH = BACKEND_DIR / "benchmark_results.png"
BUDGETS = [4, 8, 12, 16, 20]
REFERENCE_BUDGET = 12
SAMPLE_ENERGY = 0.0028
IDLE_ENERGY_PER_S = 0.000025
ACTION_RATES = np.array(
    [
        (SAMPLE_ENERGY + IDLE_ENERGY_PER_S * (ms / 1000.0)) / stride
        for ms, stride in zip(INTERVALS_MS, STRIDES)
    ],
    dtype=np.float32,
)


def evaluate_periodic(
    values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    anomaly_events: list[tuple[int, int]],
    budget: float,
    sample_energy: float = SAMPLE_ENERGY,
    idle_energy_per_s: float = IDLE_ENERGY_PER_S,
) -> dict:
    z = (values - mean) / std
    n = len(values)
    end_idx = n - 1
    total_time_s = end_idx * 2.0
    idle_total = idle_energy_per_s * total_time_s
    avail_active = max(0.0, budget - idle_total)
    max_samples = max(2, int(avail_active / sample_energy))
    sample_positions = np.unique(np.round(np.linspace(0, end_idx, min(max_samples, n))).astype(int))
    if sample_positions[-1] != end_idx:
        sample_positions = np.append(sample_positions, end_idx)
    total_sq_error = 0.0
    total_steps = 0
    detected: dict[int, float] = {}
    held_z = z[0].copy()
    prev_idx = 0
    battery_used = 0.0
    for next_idx in sample_positions[1:]:
        step_span = int(next_idx - prev_idx)
        interval_s = step_span * 2.0
        cost = sample_energy + idle_energy_per_s * interval_s
        if battery_used + cost > budget:
            diffs = z[prev_idx + 1 : end_idx + 1] - held_z[None, :]
            total_sq_error += float(np.sum(np.mean(diffs * diffs, axis=1)))
            total_steps += end_idx - prev_idx
            break
        battery_used += cost
        diffs = z[prev_idx + 1 : next_idx + 1] - held_z[None, :]
        total_sq_error += float(np.sum(np.mean(diffs * diffs, axis=1)))
        total_steps += step_span
        for ev_id, (ev_s, ev_e) in enumerate(anomaly_events):
            if ev_id not in detected and ev_s <= next_idx <= ev_e:
                detected[ev_id] = float((next_idx - ev_s) * 2.0)
        held_z = z[next_idx].copy()
        prev_idx = int(next_idx)
    mse = total_sq_error / max(1, total_steps)
    n_events = len(anomaly_events)
    recall = (100.0 * len(detected) / n_events) if n_events > 0 else 100.0
    delay = float(np.mean(list(detected.values()))) if detected else 15.0
    return {
        "battery": round(min(battery_used, float(budget)), 2),
        "mse": round(mse, 4),
        "recall": round(recall, 2),
        "delay": round(delay, 2),
    }


def run_threshold_policy(
    env: SensorSamplingEnv,
    budget: float,
    t_low: float,
    t_high: float,
) -> dict:
    obs, _ = env.reset(options={"initial_battery": float(budget)})
    done = False
    info: dict = {}
    while not done:
        uncertainty = float(obs[0])
        if uncertainty >= t_high:
            action = 0
        elif uncertainty >= t_low:
            action = 1
        else:
            action = 2
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return info


def calibrate_threshold_pair(
    val_env: SensorSamplingEnv,
    budget: float,
) -> tuple[float, float]:
    best_pair = (0.30, 0.65)
    best_score = float("inf")
    candidates_low = [0.002, 0.008, 0.018, 0.035, 0.06, 0.10, 0.16, 0.25, 0.40, 0.60]
    candidates_high = [0.012, 0.025, 0.045, 0.08, 0.14, 0.24, 0.38, 0.56, 0.75, 0.90]
    for tl in candidates_low:
        for th in candidates_high:
            if th <= tl + 0.008:
                continue
            metrics = run_threshold_policy(val_env, budget, tl, th)
            if metrics["battery"] > budget * 0.94:
                continue
            score = metrics["mse"] - 0.0035 * metrics["recall"] + 0.012 * metrics["delay"]
            if score < best_score:
                best_score = score
                best_pair = (tl, th)
    return best_pair


def ppo_action_with_dual(model: PPO, obs: np.ndarray, dual_lambda: float) -> int:
    obs_tensor = torch.as_tensor(obs[None, :], dtype=torch.float32, device=model.device)
    with torch.no_grad():
        dist = model.policy.get_distribution(obs_tensor)
        logits = dist.distribution.logits.cpu().numpy()[0]
    scores = logits - dual_lambda * (ACTION_RATES * 1000.0)
    return int(np.argmax(scores))


def run_ppo_policy(model: PPO, env: SensorSamplingEnv, budget: float, dual_lambda: float) -> dict:
    obs, _ = env.reset(options={"initial_battery": float(budget)})
    done = False
    info: dict = {}
    while not done:
        action = ppo_action_with_dual(model, obs, dual_lambda)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return info


def calibrate_ppo_dual(model: PPO, val_env: SensorSamplingEnv, budget: float) -> float:
    target = budget * 0.94
    low, high = -6.0, 12.0
    best_lam = high
    best_score = float("inf")
    for _ in range(14):
        mid = 0.5 * (low + high)
        metrics = run_ppo_policy(model, val_env, budget, mid)
        if metrics["battery"] > target:
            low = mid
        else:
            high = mid
            score = metrics["mse"] - 0.004 * metrics["recall"] + 0.012 * metrics["delay"]
            if score < best_score:
                best_score = score
                best_lam = mid
    return best_lam


def save_benchmark_plot(payload: dict) -> None:
    tradeoff = payload["tradeoff_curve"]
    recall = payload["recall_curve"]
    delay = payload["delay_curve"]
    budgets = [row["budget"] for row in tradeoff]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)
    styles = [
        ("periodic", "Periodic (Fixed Interval)", "#64748b", "--", "o"),
        ("threshold", "Uncertainty-Threshold", "#f59e0b", "-.", "s"),
        ("ppo", "RL Controller (PPO)", "#10b981", "-", "^"),
    ]
    for key, label, color, ls, marker in styles:
        axes[0].plot(budgets, [r[key] for r in tradeoff], label=label, color=color, linestyle=ls, marker=marker, linewidth=2.2)
    axes[0].set_title("Energy vs. Reconstruction Error")
    axes[0].set_xlabel("Energy Budget (Battery %)")
    axes[0].set_ylabel("Reconstruction MSE (lower is better)")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(frameon=False, fontsize=8.5)
    x = np.arange(len(budgets))
    width = 0.25
    for i, (key, label, color, _, _) in enumerate(styles):
        axes[1].bar(x + (i - 1) * width, [r[key] for r in recall], width=width, label=label, color=color)
    axes[1].set_title("Anomaly Recall Across Budgets")
    axes[1].set_xlabel("Energy Budget (Battery %)")
    axes[1].set_ylabel("Anomaly Recall (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{b}%" for b in budgets])
    axes[1].set_ylim(0, 112)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.5)
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=8.5, loc="lower right")
    for key, label, color, ls, marker in styles:
        axes[2].plot(budgets, [r[key] for r in delay], label=label, color=color, linestyle=ls, marker=marker, linewidth=2.2)
    axes[2].set_title("Average Anomaly Detection Delay")
    axes[2].set_xlabel("Energy Budget (Battery %)")
    axes[2].set_ylabel("Avg Detection Delay (s)")
    axes[2].grid(True, linestyle=":", alpha=0.5)
    axes[2].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Offline RL Adaptive Sampling Benchmarks (Intel Lab Mote 1 Held-Out Test Split)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOT_PATH)
    plt.close(fig)


def main() -> None:
    splits = prepare_dataset_splits(DATA_PATH)
    train_values = splits["train_df"][FEATURE_COLS].to_numpy(dtype=np.float32)
    test_values = splits["test_df"][FEATURE_COLS].to_numpy(dtype=np.float32)
    mean = splits["mean"]
    std = splits["std"]
    test_len = len(test_values) - 1
    train_env = Monitor(
        SensorSamplingEnv(
            values=train_values,
            mean=mean,
            std=std,
            anomaly_mask=splits["train_mask"],
            anomaly_events=splits["train_events"],
            episode_length=test_len,
            initial_battery=12.0,
            sample_energy=SAMPLE_ENERGY,
            idle_energy_per_s=IDLE_ENERGY_PER_S,
            energy_weight=16.5,
            random_start=True,
            randomize_budget=True,
            min_budget=8.0,
            max_budget=100.0,
        )
    )
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.02,
        policy_kwargs={"net_arch": [64, 64]},
        seed=42,
        verbose=0,
    )
    model.learn(total_timesteps=180000)
    model.save(str(MODEL_PATH))
    val_start = max(0, len(train_values) - len(test_values))
    val_events = [
        (s - val_start, e - val_start)
        for s, e in splits["train_events"]
        if s >= val_start
    ]
    val_env = SensorSamplingEnv(
        values=train_values[val_start:],
        mean=mean,
        std=std,
        anomaly_mask=splits["train_mask"][val_start:],
        anomaly_events=val_events,
        episode_length=len(train_values[val_start:]) - 1,
        sample_energy=SAMPLE_ENERGY,
        idle_energy_per_s=IDLE_ENERGY_PER_S,
        random_start=False,
        randomize_budget=False,
    )
    test_env = SensorSamplingEnv(
        values=test_values,
        mean=mean,
        std=std,
        anomaly_mask=splits["test_mask"],
        anomaly_events=splits["test_events"],
        episode_length=test_len,
        sample_energy=SAMPLE_ENERGY,
        idle_energy_per_s=IDLE_ENERGY_PER_S,
        random_start=False,
        randomize_budget=False,
    )
    tradeoff_curve = []
    recall_curve = []
    delay_curve = []
    summary = []
    for budget in BUDGETS:
        periodic_metrics = evaluate_periodic(
            test_values,
            mean,
            std,
            splits["test_events"],
            float(budget),
        )
        t_low, t_high = calibrate_threshold_pair(val_env, float(budget))
        threshold_metrics = run_threshold_policy(test_env, float(budget), t_low, t_high)
        dual_lam = calibrate_ppo_dual(model, val_env, float(budget))
        ppo_metrics = run_ppo_policy(model, test_env, float(budget), dual_lam)
        print(
            f"Budget {budget}% | Periodic MSE={periodic_metrics['mse']} R={periodic_metrics['recall']}% B={periodic_metrics['battery']}% | "
            f"Threshold MSE={threshold_metrics['mse']} R={threshold_metrics['recall']}% B={threshold_metrics['battery']}% | "
            f"PPO(lam={dual_lam:.2f}) MSE={ppo_metrics['mse']} R={ppo_metrics['recall']}% D={ppo_metrics['delay']}s B={ppo_metrics['battery']}%"
        )
        tradeoff_curve.append(
            {
                "budget": budget,
                "periodic": round(periodic_metrics["mse"], 4),
                "threshold": round(threshold_metrics["mse"], 4),
                "ppo": round(ppo_metrics["mse"], 4),
            }
        )
        recall_curve.append(
            {
                "budget": f"{budget}%",
                "periodic": round(periodic_metrics["recall"], 1),
                "threshold": round(threshold_metrics["recall"], 1),
                "ppo": round(ppo_metrics["recall"], 1),
            }
        )
        delay_curve.append(
            {
                "budget": budget,
                "periodic": round(periodic_metrics["delay"], 2),
                "threshold": round(threshold_metrics["delay"], 2),
                "ppo": round(ppo_metrics["delay"], 2),
            }
        )
        if budget == REFERENCE_BUDGET:
            summary = [
                {
                    "strategy": "Periodic (Fixed Interval)",
                    "battery": round(periodic_metrics["battery"], 1),
                    "mse": round(periodic_metrics["mse"], 4),
                    "recall": round(periodic_metrics["recall"], 1),
                    "delay": round(periodic_metrics["delay"], 2),
                },
                {
                    "strategy": "Uncertainty-Threshold",
                    "battery": round(threshold_metrics["battery"], 1),
                    "mse": round(threshold_metrics["mse"], 4),
                    "recall": round(threshold_metrics["recall"], 1),
                    "delay": round(threshold_metrics["delay"], 2),
                },
                {
                    "strategy": "RL Controller (PPO)",
                    "battery": round(ppo_metrics["battery"], 1),
                    "mse": round(ppo_metrics["mse"], 4),
                    "recall": round(ppo_metrics["recall"], 1),
                    "delay": round(ppo_metrics["delay"], 2),
                },
            ]
    payload = {
        "dataset": "Intel Berkeley Research Lab (Mote 1)",
        "reference_budget_pct": REFERENCE_BUDGET,
        "test_samples": len(test_values),
        "synthetic_anomalies": len(splits["test_events"]),
        "ground_truth_anomaly_indices": splits["test_indices"],
        "normalization": {
            "mean": [round(float(x), 6) for x in mean],
            "std": [round(float(x), 6) for x in std],
        },
        "summary": summary,
        "tradeoff_curve": tradeoff_curve,
        "recall_curve": recall_curve,
        "delay_curve": delay_curve,
    }
    BENCHMARKS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_benchmark_plot(payload)
    print(json.dumps({"summary": summary, "tradeoff_curve": tradeoff_curve, "recall_curve": recall_curve}, indent=2))


if __name__ == "__main__":
    main()
