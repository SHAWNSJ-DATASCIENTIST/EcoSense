import asyncio
import csv
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Literal
from bleak import BleakClient, BleakScanner
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import numpy as np
from pydantic import BaseModel
from stable_baselines3 import PPO
import uvicorn
from env import (
    ACTION_LABELS,
    FEATURE_COLS,
    INTERVALS_MS,
    STRIDES,
    UncertaintyEstimator,
    prepare_dataset_splits,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data.txt"
MODEL_PATH = BACKEND_DIR / "rl_sampler_model.zip"
BENCHMARKS_PATH = BACKEND_DIR / "benchmarks.json"
LOG_CSV_PATH = BACKEND_DIR / "live_log.csv"

BLE_DEVICE_NAME = "ESP32S3_RL_Node"
BLE_SERVICE_UUID = "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
BLE_TX_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"
BLE_RX_UUID = "6e400002-b5a3-f393-e0a9-e50e24dcca9e"

CSV_FIELDS = [
    "timestamp",
    "temperature",
    "humidity",
    "light",
    "voltage",
    "battery",
    "uncertainty",
    "sampling_interval_ms",
    "action_label",
    "anomaly_detected",
    "ble_connected",
]


class ControlRequest(BaseModel):
    mode: Literal["live_ble", "dataset_replay", "live", "replay"] | None = None
    policy: Literal["ppo", "periodic"] | None = None
    ble_action: Literal["connect", "disconnect", "none"] | None = None


def normalize_mode(mode: str) -> str:
    if mode in ("live", "live_ble"):
        return "live_ble"
    return "dataset_replay"


def voltage_to_battery_pct(voltage: float) -> float:
    if voltage >= 3.0:
        pct = ((voltage - 3.0) / 1.2) * 100.0
    else:
        pct = ((voltage - 2.2) / 0.6) * 100.0
    return float(np.clip(pct, 0.0, 100.0))


class ControllerRuntime:
    def __init__(self) -> None:
        self.model: PPO | None = None
        self.mode: str = "dataset_replay"
        self.policy: str = "ppo"
        self.ble_connected: bool = False
        self.ble_client: BleakClient | None = None
        self.clients: set[WebSocket] = set()
        self.recent_packets: deque[dict] = deque(maxlen=60)
        self.test_rows: list[dict] = []
        self.replay_idx: int = 0
        self.replay_battery: float = 94.0
        self.replay_last_interval_ms: int = 5000
        self.replay_clock: datetime = datetime.now(timezone.utc)
        self.ble_last_rx_ts: float | None = None
        self.estimator: UncertaintyEstimator | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.replay_task: asyncio.Task | None = None
        self.ble_lock = asyncio.Lock()

    def ensure_csv(self) -> None:
        if not LOG_CSV_PATH.exists():
            with LOG_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()

    def append_csv(self, packet: dict) -> None:
        self.ensure_csv()
        with LOG_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writerow({k: packet[k] for k in CSV_FIELDS})

    def load_resources(self) -> None:
        self.ensure_csv()
        if MODEL_PATH.exists():
            self.model = PPO.load(str(MODEL_PATH))
        splits = prepare_dataset_splits(DATA_PATH)
        mean = splits["mean"]
        std = splits["std"]
        if BENCHMARKS_PATH.exists():
            meta = json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))
            norm = meta.get("normalization")
            if norm and "mean" in norm and "std" in norm:
                mean = np.array(norm["mean"], dtype=np.float32)
                std = np.array(norm["std"], dtype=np.float32)
        self.estimator = UncertaintyEstimator(mean=mean, std=std)
        test_df = splits["test_df"]
        self.test_rows = [
            {
                "temperature": float(row.temperature),
                "humidity": float(row.humidity),
                "light": float(row.light),
                "voltage": float(row.voltage),
            }
            for row in test_df.itertuples(index=False)
        ]

    def predict_interval(self, uncertainty: float, elapsed_s: float, battery: float) -> tuple[int, int]:
        if self.policy == "periodic" or self.model is None:
            return 5000, 1
        state = np.array(
            [
                np.clip(uncertainty, 0.0, 1.0),
                np.clip(elapsed_s / 15.0, 0.0, 1.0),
                np.clip(battery / 100.0, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        action, _ = self.model.predict(state, deterministic=True)
        act_idx = int(action)
        return INTERVALS_MS[act_idx], act_idx

    def run_inference(
        self,
        temperature: float,
        humidity: float,
        light: float,
        voltage: float,
        battery: float,
        elapsed_s: float,
        timestamp_iso: str,
    ) -> tuple[dict, int]:
        assert self.estimator is not None
        reading = np.array([temperature, humidity, light], dtype=np.float32)
        uncertainty, anomaly_detected = self.estimator.update(reading)
        interval_ms, act_idx = self.predict_interval(uncertainty, elapsed_s, battery)
        packet = {
            "timestamp": timestamp_iso,
            "temperature": round(float(temperature), 2),
            "humidity": round(float(humidity), 2),
            "light": round(float(light), 2),
            "voltage": round(float(voltage), 2),
            "battery": round(float(np.clip(battery, 0.0, 100.0)), 2),
            "uncertainty": round(float(uncertainty), 4),
            "sampling_interval_ms": int(interval_ms),
            "action_label": ACTION_LABELS[interval_ms],
            "anomaly_detected": bool(anomaly_detected),
            "ble_connected": bool(self.ble_connected),
        }
        self.recent_packets.append(packet)
        self.append_csv(packet)
        return packet, act_idx

    async def broadcast(self, packet: dict) -> None:
        if not self.clients:
            return
        payload = json.dumps(packet)
        stale: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.clients.discard(ws)

    async def handle_ble_packet(self, raw_bytes: bytes) -> None:
        try:
            data = json.loads(raw_bytes.decode("utf-8").strip())
            temperature = float(data["temperature"])
            humidity = float(data["humidity"])
            light = float(data["light"])
            voltage = float(data["voltage"])
        except Exception:
            return
        now_mono = time.monotonic()
        elapsed_s = 5.0 if self.ble_last_rx_ts is None else max(0.5, now_mono - self.ble_last_rx_ts)
        self.ble_last_rx_ts = now_mono
        battery = voltage_to_battery_pct(voltage)
        timestamp_iso = datetime.now(timezone.utc).isoformat()
        packet, _ = self.run_inference(
            temperature=temperature,
            humidity=humidity,
            light=light,
            voltage=voltage,
            battery=battery,
            elapsed_s=elapsed_s,
            timestamp_iso=timestamp_iso,
        )
        if self.ble_client and self.ble_client.is_connected:
            msg = str(packet["sampling_interval_ms"]).encode("utf-8")
            try:
                await self.ble_client.write_gatt_char(BLE_RX_UUID, msg, response=False)
            except Exception:
                try:
                    await self.ble_client.write_gatt_char(BLE_RX_UUID, msg, response=True)
                except Exception:
                    pass
        await self.broadcast(packet)

    def _on_ble_notify(self, _sender: object, data: bytearray) -> None:
        if self.loop is not None:
            asyncio.run_coroutine_threadsafe(self.handle_ble_packet(bytes(data)), self.loop)

    def _on_ble_disconnect(self, _client: BleakClient) -> None:
        self.ble_connected = False
        self.ble_client = None

    async def connect_ble(self) -> None:
        async with self.ble_lock:
            if self.ble_client and self.ble_client.is_connected:
                self.ble_connected = True
                return
            device = await BleakScanner.find_device_by_name(BLE_DEVICE_NAME, timeout=6.0)
            if device is None:
                devices = await BleakScanner.discover(timeout=4.0, return_adv=True)
                for candidate, adv in devices.values():
                    uuids = [u.lower() for u in (adv.service_uuids or [])]
                    if BLE_SERVICE_UUID.lower() in uuids or candidate.name == BLE_DEVICE_NAME:
                        device = candidate
                        break
            if device is None:
                self.ble_connected = False
                raise HTTPException(
                    status_code=503,
                    detail=f"BLE device {BLE_DEVICE_NAME} was not found nearby.",
                )
            client = BleakClient(device, disconnected_callback=self._on_ble_disconnect)
            try:
                await client.connect(timeout=10.0)
                await client.start_notify(BLE_TX_UUID, self._on_ble_notify)
            except Exception as exc:
                self.ble_connected = False
                try:
                    await client.disconnect()
                except Exception:
                    pass
                raise HTTPException(
                    status_code=503,
                    detail=f"Failed to connect to {BLE_DEVICE_NAME}: {exc}",
                ) from exc
            self.ble_client = client
            self.ble_connected = True
            self.ble_last_rx_ts = None
            if self.estimator is not None:
                self.estimator.reset()

    async def disconnect_ble(self) -> None:
        async with self.ble_lock:
            client = self.ble_client
            self.ble_client = None
            self.ble_connected = False
            if client is not None:
                try:
                    if client.is_connected:
                        await client.stop_notify(BLE_TX_UUID)
                        await client.disconnect()
                except Exception:
                    pass

    async def replay_loop(self) -> None:
        while True:
            try:
                if self.mode == "dataset_replay" and self.clients and self.test_rows:
                    row = self.test_rows[self.replay_idx]
                    elapsed_s = self.replay_last_interval_ms / 1000.0
                    self.replay_clock = self.replay_clock + timedelta(milliseconds=self.replay_last_interval_ms)
                    packet, act_idx = self.run_inference(
                        temperature=row["temperature"],
                        humidity=row["humidity"],
                        light=row["light"],
                        voltage=row["voltage"],
                        battery=self.replay_battery,
                        elapsed_s=elapsed_s,
                        timestamp_iso=self.replay_clock.isoformat(),
                    )
                    interval_ms = packet["sampling_interval_ms"]
                    self.replay_last_interval_ms = interval_ms
                    drain = 0.0028 + 0.000025 * (interval_ms / 1000.0)
                    self.replay_battery = max(5.0, self.replay_battery - drain)
                    self.replay_idx = (self.replay_idx + STRIDES[act_idx]) % len(self.test_rows)
                    if self.replay_idx < STRIDES[act_idx]:
                        self.replay_battery = 94.0
                    await self.broadcast(packet)
                    delay_s = 0.8 if interval_ms == 2000 else 1.2 if interval_ms == 5000 else 1.6
                    await asyncio.sleep(delay_s)
                else:
                    await asyncio.sleep(0.4)
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(1.0)


runtime = ControllerRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.loop = asyncio.get_running_loop()
    runtime.load_resources()
    runtime.replay_task = asyncio.create_task(runtime.replay_loop())
    try:
        yield
    finally:
        if runtime.replay_task:
            runtime.replay_task.cancel()
            try:
                await runtime.replay_task
            except asyncio.CancelledError:
                pass
        await runtime.disconnect_ble()


app = FastAPI(title="EcoSense RL Adaptive Sampling Backend", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/status")
async def get_status() -> dict:
    return {
        "mode": runtime.mode,
        "policy": runtime.policy,
        "ble_connected": runtime.ble_connected,
        "model_loaded": runtime.model is not None,
    }


@app.get("/api/benchmarks")
async def get_benchmarks() -> dict:
    if not BENCHMARKS_PATH.exists():
        raise HTTPException(status_code=404, detail="benchmarks.json not found. Run train_and_eval.py first.")
    return json.loads(BENCHMARKS_PATH.read_text(encoding="utf-8"))


@app.post("/api/control")
async def update_control(body: ControlRequest) -> dict:
    if body.policy is not None:
        runtime.policy = body.policy
    if body.mode is not None:
        next_mode = normalize_mode(body.mode)
        if next_mode != runtime.mode:
            runtime.mode = next_mode
            if runtime.estimator is not None:
                runtime.estimator.reset()
            if next_mode == "dataset_replay":
                runtime.replay_clock = datetime.now(timezone.utc)
    if body.ble_action == "connect":
        await runtime.connect_ble()
    elif body.ble_action == "disconnect":
        await runtime.disconnect_ble()
    return {
        "mode": runtime.mode,
        "policy": runtime.policy,
        "ble_connected": runtime.ble_connected,
    }


@app.get("/api/logs/csv")
async def download_logs_csv() -> FileResponse:
    runtime.ensure_csv()
    return FileResponse(
        path=str(LOG_CSV_PATH),
        media_type="text/csv",
        filename="live_log.csv",
    )


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket) -> None:
    await websocket.accept()
    runtime.clients.add(websocket)
    try:
        for packet in list(runtime.recent_packets)[-20:]:
            await websocket.send_text(json.dumps(packet))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        runtime.clients.discard(websocket)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
