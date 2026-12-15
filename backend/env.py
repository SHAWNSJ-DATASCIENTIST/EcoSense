from collections import deque
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

COLUMNS = [
    "date",
    "time",
    "epoch",
    "moteid",
    "temperature",
    "humidity",
    "light",
    "voltage",
]
FEATURE_COLS = ["temperature", "humidity", "light"]
INTERVALS_MS = [2000, 5000, 15000]
STRIDES = [1, 3, 8]
ACTION_LABELS = {
    2000: "High Alert",
    5000: "Active Sampling",
    15000: "Sleep Mode",
}


def load_clean_dataset(data_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(
        data_path,
        sep=r"\s+",
        header=None,
        names=COLUMNS,
        on_bad_lines="skip",
        low_memory=False,
    )
    df["moteid"] = pd.to_numeric(df["moteid"], errors="coerce")
    df = df[df["moteid"] == 1].copy()
    for col in ["epoch", "temperature", "humidity", "light", "voltage"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=COLUMNS)
    timestamps = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        format="mixed",
        errors="coerce",
    )
    df = df[timestamps.notna()].copy()
    df.index = timestamps[timestamps.notna()]
    df.index.name = "timestamp"
    df = df.sort_index()
    mask = (
        (df["temperature"] >= 10.0)
        & (df["temperature"] <= 45.0)
        & (df["humidity"] >= 0.0)
        & (df["humidity"] <= 100.0)
        & (df["light"] >= 0.0)
        & (df["voltage"] >= 2.2)
    )
    df = df.loc[mask, ["epoch", "moteid", "temperature", "humidity", "light", "voltage"]].copy()
    df["epoch"] = df["epoch"].astype(int)
    df["moteid"] = df["moteid"].astype(int)
    return df


def inject_synthetic_anomalies(
    df: pd.DataFrame,
    seed: int = 42,
    num_events: int = 50,
    min_duration: int = 2,
    max_duration: int = 5,
) -> tuple[pd.DataFrame, np.ndarray, list[int], list[tuple[int, int]]]:
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    anomaly_mask = np.zeros(n, dtype=bool)
    events: list[tuple[int, int]] = []
    margin = 20
    if n <= 2 * margin + max_duration:
        return out, anomaly_mask, [], events
    usable = n - 2 * margin - max_duration
    spacing = max(max_duration + 12, usable // max(num_events, 1))
    starts: list[int] = []
    pos = margin
    while pos < n - margin - max_duration and len(starts) < num_events:
        jitter = int(rng.integers(0, max(1, spacing // 2)))
        s = min(pos + jitter, n - margin - max_duration)
        if not starts or s - starts[-1] >= max_duration + 10:
            starts.append(s)
        pos += spacing
    temps = out["temperature"].to_numpy(copy=True)
    hums = out["humidity"].to_numpy(copy=True)
    lights = out["light"].to_numpy(copy=True)
    for start in starts:
        dur = int(rng.integers(min_duration, max_duration + 1))
        end = min(start + dur - 1, n - 1)
        temp_delta = float(rng.uniform(4.5, 8.5)) * float(rng.choice([-1.0, 1.0], p=[0.2, 0.8]))
        hum_delta = float(rng.uniform(10.0, 18.0)) * float(rng.choice([-1.0, 1.0], p=[0.75, 0.25]))
        light_delta = float(rng.uniform(160.0, 280.0))
        for offset in range(end - start + 1):
            idx = start + offset
            if offset == 0:
                scale = 0.45
            elif offset == end - start:
                scale = 0.55
            else:
                scale = 1.0
            temps[idx] = np.clip(temps[idx] + scale * temp_delta, 10.0, 48.0)
            hums[idx] = np.clip(hums[idx] + scale * hum_delta, 0.0, 100.0)
            lights[idx] = max(0.0, lights[idx] + scale * light_delta)
            anomaly_mask[idx] = True
        events.append((start, end))
    out["temperature"] = temps
    out["humidity"] = hums
    out["light"] = lights
    anomaly_indices = np.flatnonzero(anomaly_mask).tolist()
    return out, anomaly_mask, anomaly_indices, events


def prepare_dataset_splits(
    data_path: str | Path,
    train_ratio: float = 0.8,
) -> dict:
    df = load_clean_dataset(data_path)
    split_idx = int(len(df) * train_ratio)
    train_raw = df.iloc[:split_idx].copy()
    test_raw = df.iloc[split_idx:].copy()
    mean = train_raw[FEATURE_COLS].to_numpy(dtype=np.float64).mean(axis=0)
    std = train_raw[FEATURE_COLS].to_numpy(dtype=np.float64).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    train_df, train_mask, train_indices, train_events = inject_synthetic_anomalies(
        train_raw,
        seed=7,
        num_events=180,
        min_duration=2,
        max_duration=5,
    )
    test_df, test_mask, test_indices, test_events = inject_synthetic_anomalies(
        test_raw,
        seed=42,
        num_events=50,
        min_duration=2,
        max_duration=5,
    )
    return {
        "train_df": train_df,
        "train_mask": train_mask,
        "train_indices": train_indices,
        "train_events": train_events,
        "test_df": test_df,
        "test_mask": test_mask,
        "test_indices": test_indices,
        "test_events": test_events,
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
    }


class UncertaintyEstimator:
    def __init__(self, mean: np.ndarray, std: np.ndarray, window_size: int = 6):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.where(np.asarray(std, dtype=np.float32) < 1e-6, 1.0, np.asarray(std, dtype=np.float32))
        self.window: deque[np.ndarray] = deque(maxlen=window_size)

    def reset(self) -> None:
        self.window.clear()

    def update(self, reading: np.ndarray) -> tuple[float, bool]:
        z = (np.asarray(reading, dtype=np.float32) - self.mean) / self.std
        if not self.window:
            self.window.append(z)
            return 0.12, False
        prev_z = self.window[-1]
        history = np.stack(list(self.window), axis=0)
        median_z = np.median(history, axis=0)
        delta = float(np.linalg.norm(z - prev_z) / np.sqrt(len(z)))
        dev = float(np.linalg.norm(z - median_z) / np.sqrt(len(z)))
        combined = np.vstack([history, z[None, :]])
        rolling_std = float(np.mean(np.std(combined, axis=0)))
        raw = 0.45 * delta + 0.30 * rolling_std + 0.25 * dev
        uncertainty = float(np.clip(1.0 - np.exp(-0.85 * raw), 0.0, 1.0))
        anomaly_detected = bool(uncertainty >= 0.60 or delta >= 1.30 or dev >= 1.50)
        self.window.append(z)
        return uncertainty, anomaly_detected


class SensorSamplingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        values: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        anomaly_mask: np.ndarray,
        anomaly_events: list[tuple[int, int]],
        episode_length: int = 7200,
        initial_battery: float = 100.0,
        sample_energy: float = 0.0028,
        idle_energy_per_s: float = 0.000025,
        energy_weight: float = 9.0,
        random_start: bool = True,
        randomize_budget: bool = False,
        min_budget: float = 4.0,
        max_budget: float = 100.0,
    ):
        super().__init__()
        self.values = np.asarray(values, dtype=np.float32)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.where(np.asarray(std, dtype=np.float32) < 1e-6, 1.0, np.asarray(std, dtype=np.float32))
        self.z_values = (self.values - self.mean) / self.std
        self.anomaly_mask = np.asarray(anomaly_mask, dtype=bool)
        self.anomaly_events = list(anomaly_events)
        self.episode_length = min(int(episode_length), len(self.values) - 1)
        self.initial_battery = float(initial_battery)
        self.sample_energy = float(sample_energy)
        self.idle_energy_per_s = float(idle_energy_per_s)
        self.energy_weight = float(energy_weight)
        self.random_start = bool(random_start)
        self.randomize_budget = bool(randomize_budget)
        self.min_budget = float(min_budget)
        self.max_budget = float(max_budget)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)
        self.estimator = UncertaintyEstimator(self.mean, self.std)
        self.start_idx = 0
        self.end_idx = self.episode_length
        self.idx = 0
        self.battery = self.initial_battery
        self.start_battery = self.initial_battery
        self.battery_used = 0.0
        self.uncertainty = 0.12
        self.last_interval_ms = 5000
        self.held_z = np.zeros(3, dtype=np.float32)
        self.total_sq_error = 0.0
        self.total_steps_covered = 0
        self.samples_taken = 0
        self.episode_events: list[tuple[int, int]] = []
        self.detected_events: dict[int, float] = {}
        self.missed_events: set[int] = set()

    def _obs(self) -> np.ndarray:
        return np.array(
            [
                np.clip(self.uncertainty, 0.0, 1.0),
                np.clip(self.last_interval_ms / 15000.0, 0.0, 1.0),
                np.clip(self.battery / 100.0, 0.0, 1.0),
            ],
            dtype=np.float32,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        max_start = max(0, len(self.values) - self.episode_length - 1)
        if self.random_start and max_start > 0:
            self.start_idx = int(self.np_random.integers(0, max_start + 1))
        else:
            self.start_idx = 0
        self.end_idx = min(self.start_idx + self.episode_length, len(self.values) - 1)
        self.idx = self.start_idx
        if options and "initial_battery" in options:
            self.start_battery = float(options["initial_battery"])
        elif self.randomize_budget:
            r = float(self.np_random.random())
            if r < 0.75:
                self.start_battery = float(self.np_random.uniform(self.min_budget, 22.0))
            else:
                self.start_battery = float(self.np_random.uniform(30.0, self.max_budget))
        else:
            self.start_battery = self.initial_battery
        self.battery = self.start_battery
        self.battery_used = 0.0
        self.last_interval_ms = 5000
        self.held_z = self.z_values[self.idx].copy()
        self.estimator.reset()
        self.uncertainty, _ = self.estimator.update(self.values[self.idx])
        self.total_sq_error = 0.0
        self.total_steps_covered = 0
        self.samples_taken = 1
        self.episode_events = [
            (s, e)
            for s, e in self.anomaly_events
            if s > self.start_idx and s <= self.end_idx
        ]
        self.detected_events = {}
        self.missed_events = set()
        return self._obs(), {}

    def _accumulate_error(self, prev_idx: int, next_idx: int) -> float:
        if next_idx <= prev_idx:
            return 0.0
        diffs = self.z_values[prev_idx + 1 : next_idx + 1] - self.held_z[None, :]
        step_sq = float(np.sum(np.mean(diffs * diffs, axis=1)))
        self.total_sq_error += step_sq
        self.total_steps_covered += next_idx - prev_idx
        return step_sq / float(next_idx - prev_idx)

    def _update_events(self, prev_idx: int, next_idx: int, sampled: bool) -> tuple[int, float, int]:
        newly_detected = 0
        delay_sum = 0.0
        newly_missed = 0
        for ev_id, (ev_start, ev_end) in enumerate(self.episode_events):
            if ev_id in self.detected_events or ev_id in self.missed_events:
                continue
            if sampled and ev_start <= next_idx <= ev_end:
                delay_s = float((next_idx - ev_start) * 2.0)
                self.detected_events[ev_id] = delay_s
                newly_detected += 1
                delay_sum += delay_s
            elif ev_end < next_idx or (not sampled and next_idx >= ev_end):
                self.missed_events.add(ev_id)
                newly_missed += 1
        return newly_detected, delay_sum, newly_missed

    def step(self, action: int):
        act = int(action)
        interval_ms = INTERVALS_MS[act]
        stride = STRIDES[act]
        cost = self.sample_energy + self.idle_energy_per_s * (interval_ms / 1000.0)
        prev_idx = self.idx
        if self.battery < cost:
            remaining_rows = max(1, self.end_idx - prev_idx)
            self._accumulate_error(prev_idx, self.end_idx)
            self._update_events(prev_idx, self.end_idx, sampled=False)
            self.battery = 0.0
            self.idx = self.end_idx
            frac_left = remaining_rows / max(1, self.episode_length)
            reward = -25.0 * frac_left - 2.0
            return self._obs(), float(reward), True, False, self.get_metrics()
        self.battery = max(0.0, self.battery - cost)
        self.battery_used += cost
        self.samples_taken += 1
        next_idx = min(prev_idx + stride, self.end_idx)
        covered = max(1, next_idx - prev_idx)
        mean_mse = self._accumulate_error(prev_idx, next_idx)
        detected, delay_sum, missed = self._update_events(prev_idx, next_idx, sampled=True)
        self.idx = next_idx
        self.held_z = self.z_values[next_idx].copy()
        self.last_interval_ms = interval_ms
        self.uncertainty, anomaly_flag = self.estimator.update(self.values[next_idx])
        low_batt_guard = 35.0 * float(np.exp(-self.battery / 1.8))
        energy_saved = max(0.0, covered * self.sample_energy - cost)
        step_sq = min(mean_mse * covered, 18.0)
        reward = (
            (self.energy_weight + low_batt_guard) * energy_saved
            - 0.30 * step_sq
            + 3.0 * detected
            - 0.25 * delay_sum
            - 4.0 * missed
        )
        if anomaly_flag and act == 0:
            reward += 0.30
        elif self.uncertainty < 0.14 and act == 2:
            reward += 0.08
        elif 0.14 <= self.uncertainty < 0.50 and act == 1:
            reward += 0.35
        terminated = self.idx >= self.end_idx
        info = self.get_metrics() if terminated else {}
        return self._obs(), float(reward), terminated, False, info

    def get_metrics(self) -> dict:
        mse = self.total_sq_error / max(1, self.total_steps_covered)
        n_events = len(self.episode_events)
        n_det = len(self.detected_events)
        recall = (100.0 * n_det / n_events) if n_events > 0 else 100.0
        avg_delay = float(np.mean(list(self.detected_events.values()))) if n_det > 0 else 15.0
        return {
            "battery": round(self.battery_used, 3),
            "mse": round(mse, 4),
            "recall": round(recall, 2),
            "delay": round(avg_delay, 2),
            "samples_taken": self.samples_taken,
            "detected_events": n_det,
            "total_events": n_events,
        }
