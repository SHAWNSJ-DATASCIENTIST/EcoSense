import { z } from "zod";

export const API_CONFIG = {
  baseUrl: import.meta.env["VITE_API_BASE_URL"] || "http://localhost:8000",
  wsUrl: import.meta.env["VITE_WS_URL"] || "ws://localhost:8000/ws/live",
};

export type Mode = "live_ble" | "dataset_replay";
export type Policy = "ppo" | "periodic";
export type BleAction = "connect" | "disconnect" | "none";
export type Control = { mode: Mode; policy: Policy; ble_action: BleAction };

const statusSchema = z.object({
  mode: z.enum(["live_ble", "dataset_replay"]),
  policy: z.enum(["ppo", "periodic"]),
  ble_connected: z.boolean(),
  model_loaded: z.boolean().optional(),
});
export type ControllerStatus = z.infer<typeof statusSchema>;

const packetSchema = z.object({
  timestamp: z.string(),
  temperature: z.number(),
  humidity: z.number(),
  light: z.number(),
  voltage: z.number(),
  battery: z.number().min(0).max(100),
  uncertainty: z.number().min(0).max(1),
  sampling_interval_ms: z.number().positive(),
  action_label: z.string(),
  anomaly_detected: z.boolean(),
  ble_connected: z.boolean(),
});
export type Packet = z.infer<typeof packetSchema>;

const benchmarkRowSchema = z.object({
  strategy: z.string(),
  battery: z.number(),
  mse: z.number(),
  recall: z.number(),
  delay: z.number(),
});
export type Benchmark = z.infer<typeof benchmarkRowSchema>;

const tradeoffPointSchema = z.object({
  budget: z.number(),
  periodic: z.number(),
  threshold: z.number(),
  ppo: z.number(),
});

const recallPointSchema = z.object({
  budget: z.string(),
  periodic: z.number(),
  threshold: z.number(),
  ppo: z.number(),
});

const benchmarksDataSchema = z.object({
  dataset: z.string(),
  reference_budget_pct: z.number(),
  test_samples: z.number(),
  synthetic_anomalies: z.number(),
  summary: z.array(benchmarkRowSchema),
  tradeoff_curve: z.array(tradeoffPointSchema),
  recall_curve: z.array(recallPointSchema),
});
export type BenchmarksData = z.infer<typeof benchmarksDataSchema>;

export function parsePacket(raw: unknown): Packet {
  return packetSchema.parse(raw);
}

export async function getStatus(): Promise<ControllerStatus> {
  const response = await fetch(`${API_CONFIG.baseUrl}/api/status`);
  if (!response.ok) throw new Error("Unable to reach controller backend.");
  return statusSchema.parse(await response.json());
}

export function subscribeTelemetry(
  onPacket: (packet: Packet) => void,
  onError: (message: string) => void,
): () => void {
  let closed = false;
  let socket: WebSocket | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;

  const connect = () => {
    if (closed) return;
    socket = new WebSocket(API_CONFIG.wsUrl);
    socket.onmessage = (event) => {
      try {
        onPacket(packetSchema.parse(JSON.parse(String(event.data))));
      } catch {
        onError("An invalid telemetry packet was received.");
      }
    };
    socket.onerror = () => {
      if (!closed) onError("Cannot reach the telemetry server at ws://localhost:8000/ws/live.");
    };
    socket.onclose = () => {
      if (closed) return;
      onError("Telemetry connection closed. Reconnecting...");
      retryTimer = setTimeout(connect, 2000);
    };
  };

  connect();

  return () => {
    closed = true;
    if (retryTimer !== null) clearTimeout(retryTimer);
    if (socket !== null) {
      socket.onclose = null;
      socket.onerror = null;
      socket.onmessage = null;
      socket.close();
    }
  };
}

export async function sendControl(control: Control): Promise<ControllerStatus> {
  const response = await fetch(`${API_CONFIG.baseUrl}/api/control`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(control),
  });
  if (!response.ok) {
    let message = "Controller update failed.";
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) message = payload.detail;
    } catch {
      message = `Controller update failed (${response.status}).`;
    }
    throw new Error(message);
  }
  return statusSchema.parse(await response.json());
}

export async function getBenchmarks(): Promise<BenchmarksData> {
  const response = await fetch(`${API_CONFIG.baseUrl}/api/benchmarks`);
  if (!response.ok) throw new Error("Benchmark server is unavailable.");
  return benchmarksDataSchema.parse(await response.json());
}

export function packetsToCSV(packets: Packet[]): string {
  const keys: (keyof Packet)[] = [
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
  ];
  const escape = (value: unknown) => `"${String(value).replaceAll('"', '""')}"`;
  return [
    keys.join(","),
    ...packets.map((packet) => keys.map((key) => escape(packet[key])).join(",")),
  ].join("\r\n");
}

export async function downloadCSV(): Promise<void> {
  const response = await fetch(`${API_CONFIG.baseUrl}/api/logs/csv`);
  if (!response.ok) throw new Error("CSV export failed. Please try again.");
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "live_log.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
