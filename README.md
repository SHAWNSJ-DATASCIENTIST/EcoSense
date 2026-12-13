# EcoSense — RL-Driven Adaptive Sensor Sampling & BLE HIL Dashboard

EcoSense is an end-to-end **Reinforcement Learning (PPO) adaptive sampling controller** and **BLE Hardware-in-the-Loop (HIL) monitoring dashboard** for battery-constrained IoT sensor nodes.

Trained offline on the **Intel Berkeley Research Lab** dataset (Mote 1), the PPO agent dynamically selects between **2s (High Alert)**, **5s (Active Sampling)**, and **15s (Sleep Mode)** intervals to minimize reconstruction error and anomaly detection delay while conserving battery life.

---

## System Architecture

```text
data.txt (Intel Lab) ─▶ backend/env.py (Cleaning + SensorSamplingEnv)
                              │
                              ▼
                    backend/train_and_eval.py (SB3 PPO + Benchmarks)
                              │
        ┌─────────────────────┴─────────────────────┐
        ▼                                           ▼
backend/rl_sampler_model.zip              backend/benchmarks.json & .png
        │
        ▼
backend/server.py (FastAPI + WebSocket /ws/live + bleak BLE GATT)
        │
        ▼
src/ (React / TanStack Start / Recharts Dashboard)
```

---

## Key Features

- **Offline RL Pipeline (`backend/env.py`, `backend/train_and_eval.py`):**
  - Cleans and chronologically splits Intel Berkeley Lab sensor data (`moteid == 1`), injects controlled synthetic anomalies on the held-out test split, and trains a Stable-Baselines3 **PPO** policy (`MlpPolicy [64, 64]`).
  - Benchmarks PPO against **Periodic (Fixed Interval)** and **Uncertainty-Threshold** baselines across matched battery budgets (`4%`–`20%`).
- **FastAPI + WebSocket + BLE HIL Backend (`backend/server.py`):**
  - **`live_ble` mode:** Connects to `ESP32S3_RL_Node` over Bluetooth Low Energy (`bleak`), receives UTF-8 JSON sensor packets, runs PPO inference, writes the chosen sampling interval (`2000`, `5000`, or `15000` ms) back to the node, and logs every packet to `backend/live_log.csv`.
  - **`dataset_replay` mode:** Streams held-out test split rows through the exact same RL inference loop for hardware-free operation.
- **Real-Time Dashboard (`src/`):**
  - Live telemetry charts, sampling interval decisions, uncertainty gauge, anomaly alerts, BLE/Mode/Policy controls, CSV export, and Offline Benchmarks view.

---

## Quick Start

### 1. Backend Setup

```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
```

*(Optional)* Re-run offline training and benchmarking:

```bash
backend/.venv/bin/python backend/train_and_eval.py
```

Start the FastAPI + WebSocket server on port `8000`:

```bash
backend/.venv/bin/python backend/server.py
```

### 2. Frontend Setup

Copy `.env.example` to `.env` if you want to customize endpoints:

```bash
cp .env.example .env
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/ws/live` | `WebSocket` | Streams live/replayed telemetry & RL decisions |
| `/api/benchmarks` | `GET` | Returns `backend/benchmarks.json` |
| `/api/control` | `POST` | Updates `{ mode, policy, ble_action }` |
| `/api/logs/csv` | `GET` | Downloads `backend/live_log.csv` |
| `/api/status` | `GET` | Returns current mode, policy, BLE & model status |
