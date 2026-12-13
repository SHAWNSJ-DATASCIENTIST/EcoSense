import { describe, expect, it } from "vitest";
import { packetsToCSV, parsePacket, type Packet } from "@/services/api";

describe("Telemetry schema and export", () => {
  const sample: Packet = {
    timestamp: "2026-12-13T14:32:00.000Z",
    temperature: 19.16,
    humidity: 38.8,
    light: 45.08,
    voltage: 2.69,
    battery: 81.67,
    uncertainty: 0.142,
    sampling_interval_ms: 15000,
    action_label: 'Sleep, "energy saver"',
    anomaly_detected: false,
    ble_connected: true,
  };

  it("validates a live backend telemetry packet", () => {
    const parsed = parsePacket(sample);
    expect(parsed.sampling_interval_ms).toBe(15000);
    expect(parsed.ble_connected).toBe(true);
  });

  it("exports packet schema and escapes CSV text", () => {
    const csv = packetsToCSV([sample]);
    expect(csv.split("\r\n")).toHaveLength(2);
    expect(csv).toContain('"Sleep, ""energy saver"""');
    expect(csv).toContain("sampling_interval_ms");
    expect(csv).toContain('"15000"');
  });
});
