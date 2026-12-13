import { useEffect, useState, type ReactNode } from "react";
import { useHydrated } from "@tanstack/react-router";
import { Activity, ArrowDownToLine, ArrowUpRight, Battery, Bluetooth, BrainCircuit, Check, ChevronDown, Cpu, Droplets, FlaskConical, Pause, Play, Radio, ShieldCheck, Sun, Thermometer, Timer, TriangleAlert, Waves, Zap } from "lucide-react";
import { Area, Bar, BarChart, CartesianGrid, ComposedChart, Line, LineChart, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { downloadCSV, getStatus, sendControl, subscribeTelemetry, type BenchmarksData, type Control, type Mode, type Packet, type Policy } from "@/services/api";

const colors = { cyan: "var(--chart-1)", emerald: "var(--chart-2)", amber: "var(--warning)", red: "var(--destructive)", muted: "var(--muted-foreground)" };
const tooltipStyle = { background: "var(--popover)", border: "1px solid var(--border)", borderRadius: 6, color: "var(--foreground)", fontSize: 12 };
const time = (timestamp: string) => timestamp.slice(11, 19);

function Badge({ children, tone = "muted" }: { children: ReactNode; tone?: string }) {
  return <span className={`status-badge tone-${tone}`}>{children}</span>;
}

function PanelHeading({ icon, title, subtitle, side }: { icon: ReactNode; title: string; subtitle?: string; side?: ReactNode }) {
  return <div className="panel-heading"><div><h2>{icon}{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{side}</div>;
}

function Metric({ label, icon, children, footer }: { label: string; icon: ReactNode; children: ReactNode; footer: ReactNode }) {
  return <section className="metric-card"><div className="metric-label">{label}{icon}</div>{children}<div className="metric-footer">{footer}</div></section>;
}

export function LiveDashboard({ connected, onConnectedChange }: { connected: boolean; onConnectedChange: (connected: boolean) => void }) {
  const hydrated = useHydrated();
  const [packets, setPackets] = useState<Packet[]>([]);
  const [mode, setMode] = useState<Mode>("dataset_replay");
  const [policy, setPolicy] = useState<Policy>("ppo");
  const [paused, setPaused] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const latest = packets.at(-1);

  useEffect(() => {
    let active = true;
    getStatus()
      .then((status) => {
        if (!active) return;
        setMode(status.mode);
        setPolicy(status.policy);
        onConnectedChange(status.ble_connected);
      })
      .catch(() => {});
    return () => { active = false; };
  }, [onConnectedChange]);

  useEffect(() => {
    if (paused) return;
    return subscribeTelemetry(
      (packet) => {
        setPackets((prev) => [...prev.slice(-59), packet]);
        onConnectedChange(packet.ble_connected);
        setError("");
      },
      setError,
    );
  }, [paused, onConnectedChange]);

  async function update(next: Partial<Control>) {
    const control: Control = { mode, policy, ble_action: "none", ...next };
    setPending(true);
    setError("");
    try {
      const status = await sendControl(control);
      setMode(status.mode);
      setPolicy(status.policy);
      onConnectedChange(status.ble_connected);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to update controller.");
    } finally {
      setPending(false);
    }
  }

  const chartData = packets.slice(-35).map((p) => ({
    ...p,
    time: time(p.timestamp),
    normalizedLight: +(p.light / 10).toFixed(2),
    interval: p.sampling_interval_ms / 1000,
  }));
  const anomaly = latest?.anomaly_detected ?? false;
  const streaming = hydrated && !paused && (connected || mode === "dataset_replay");

  return <>
    <div className="page-intro">
      <div><h1>Live Node & RL Controller</h1></div>
      <div className="intro-meta"><Badge tone={streaming ? "emerald" : "muted"}><span className="tiny-dot" />{streaming ? "Streaming" : "Stream paused"}</Badge></div>
    </div>
    <section className="control-bar" aria-label="Node controls">
      <div className="device-control">
        <div className="device-icon"><Bluetooth size={19} /></div>
        <div>
          <span className="control-caption">BLE CONNECTION</span>
          <div className="device-name">ESP32S3_RL_Node <Badge tone={connected ? "emerald" : "muted"}><span className="tiny-dot" />{connected ? "Connected" : "Disconnected"}</Badge></div>
        </div>
        <button className="small-button" disabled={pending} onClick={() => update({ ble_action: connected ? "disconnect" : "connect" })}>{connected ? "Disconnect" : "Connect"}</button>
      </div>
      <div className="mode-control">
        <span className="control-caption">DATA SOURCE</span>
        <div className="segmented" aria-label="Data source">
          <button aria-pressed={mode === "live_ble"} disabled={pending} onClick={() => update({ mode: "live_ble" })}><Radio size={13} />Live BLE</button>
          <button aria-pressed={mode === "dataset_replay"} disabled={pending} onClick={() => update({ mode: "dataset_replay" })}><Play size={12} />Dataset Replay</button>
        </div>
      </div>
      <div className="policy-control">
        <label className="control-caption" htmlFor="policy">ACTIVE POLICY</label>
        <div className="select-wrap">
          <BrainCircuit size={15} />
          <select id="policy" value={policy} disabled={pending} onChange={(e) => update({ policy: e.target.value as Policy })}>
            <option value="ppo">RL Agent (PPO)</option>
            <option value="periodic">Fixed Periodic (5s)</option>
          </select>
          <ChevronDown size={14} />
        </div>
      </div>
    </section>
    {error && <div className="error-banner" role="alert"><TriangleAlert size={16} />{error}</div>}
    <div className="stream-note">
      <FlaskConical size={13} />
      {mode === "live_ble" ? "Live BLE telemetry (ESP32S3_RL_Node)" : "Intel Lab test-split replay via PPO backend"}
      <span>WebSocket ws://localhost:8000/ws/live <span className="note-divider">/</span> Logged to live_log.csv</span>
    </div>
    <div className="metrics-grid">
      <Metric
        label="Current sampling interval"
        icon={<Timer size={17} />}
        footer={<><span className={`tiny-dot ${anomaly ? "warning-dot" : ""}`} />{policy === "ppo" ? "Adaptive policy · PPO agent" : "Fixed periodic policy"}</>}
      >
        <div className="metric-value">
          <span className={anomaly ? "text-destructive" : "text-primary"}>{latest ? latest.sampling_interval_ms / 1000 : "--"}<small>s</small></span>
          <Badge tone={anomaly ? "red" : "emerald"}>{latest ? latest.action_label : "Waiting"}</Badge>
        </div>
        <div className="metric-subtext">{latest?.sampling_interval_ms === 15000 ? "Saving energy between observations" : "Capturing environmental changes"}</div>
      </Metric>
      <Metric
        label="Remaining battery"
        icon={<Battery size={18} />}
        footer={<><Zap size={12} /> <span className="mono">{latest ? `${latest.voltage.toFixed(2)} V` : "-- V"}</span><span className="push-right">Live node estimate</span></>}
      >
        <div className="metric-value">{latest ? latest.battery.toFixed(1) : "--"}<small>%</small><Badge tone={(latest?.battery ?? 100) < 20 ? "red" : "emerald"}>{(latest?.battery ?? 100) < 20 ? "Low" : "Healthy"}</Badge></div>
        <div className="battery-track" role="progressbar" aria-label="Remaining battery" aria-valuenow={latest?.battery ?? 0} aria-valuemin={0} aria-valuemax={100}><span style={{ width: `${latest?.battery ?? 0}%` }} /></div>
      </Metric>
      <Metric
        label="Reconstruction uncertainty"
        icon={<Waves size={17} />}
        footer={<><span className="tiny-dot" />Normalized rolling delta/variance <span className="push-right mono">0 — 1</span></>}
      >
        <div className="metric-value">{latest ? latest.uncertainty.toFixed(2) : "--"}<Badge tone={(latest?.uncertainty ?? 0) > .65 ? "red" : (latest?.uncertainty ?? 0) > .3 ? "amber" : "cyan"}>{(latest?.uncertainty ?? 0) > .65 ? "High" : (latest?.uncertainty ?? 0) > .3 ? "Medium" : "Low"}</Badge></div>
        <div className="uncertainty-track"><span style={{ left: `${(latest?.uncertainty ?? 0) * 100}%` }} /></div>
      </Metric>
      <Metric
        label="Anomaly status"
        icon={<ShieldCheck size={17} />}
        footer={<><Check size={13} />{anomaly ? "High-frequency sampling engaged" : "All sensor readings within range"}</>}
      >
        <div className={`anomaly-value ${anomaly ? "text-destructive" : "text-success"}`}>{anomaly ? <TriangleAlert size={26} /> : <ShieldCheck size={26} />}{anomaly ? "Anomaly Detected" : "Normal"}</div>
        <div className="metric-subtext">{anomaly ? "Environmental deviation detected" : "No active environmental anomalies"}</div>
      </Metric>
    </div>
    <div className="sensor-strip">
      <span className="sensor-strip-title"><Activity size={15} />SENSOR READINGS</span>
      <Sensor icon={<Thermometer size={16} />} name="Temperature" value={latest ? latest.temperature.toFixed(1) : "--"} unit="°C" tone="cyan" />
      <Sensor icon={<Droplets size={16} />} name="Humidity" value={latest ? latest.humidity.toFixed(1) : "--"} unit="%" tone="emerald" />
      <Sensor icon={<Sun size={16} />} name="Ambient light" value={latest ? latest.light.toFixed(1) : "--"} unit="lux" tone="amber" />
      <Sensor icon={<Zap size={16} />} name="Voltage" value={latest ? latest.voltage.toFixed(2) : "--"} unit="V" tone="muted" />
      <span className="sensor-update mono">{latest ? `Updated ${time(latest.timestamp)} UTC` : "Awaiting telemetry"}</span>
    </div>
    <div className="charts-grid">
      <section className="panel">
        <PanelHeading icon={<Activity size={16} />} title="Environmental telemetry" side={<div className="chart-actions"><Badge tone={streaming ? "cyan" : "muted"}><span className="tiny-dot" />{streaming ? "LIVE" : "PAUSED"}</Badge><button className="icon-button" aria-label={paused ? "Resume telemetry" : "Pause telemetry"} onClick={() => setPaused((p) => !p)}>{paused ? <Play size={14} /> : <Pause size={14} />}</button></div>} />
        <div className="chart-legend"><Legend tone="cyan">Temperature (°C)</Legend><Legend tone="secondary">Humidity (%)</Legend><Legend tone="amber">Light (lux ÷ 10)</Legend><span className="legend-anomaly"><span />Anomaly</span></div>
        <div className="chart-surface">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 18, right: 18, left: -21, bottom: 0 }}>
              <defs><linearGradient id="tempFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={colors.cyan} stopOpacity={.15} /><stop offset="100%" stopColor={colors.cyan} stopOpacity={0} /></linearGradient></defs>
              <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 5" vertical={false} />
              <XAxis dataKey="time" tick={{ fill: colors.muted, fontSize: 10 }} axisLine={false} tickLine={false} minTickGap={65} dy={10} />
              <YAxis domain={[0, 80]} ticks={[0, 20, 40, 60, 80]} tick={{ fill: colors.muted, fontSize: 11 }} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={tooltipStyle} />
              <Area type="monotone" dataKey="temperature" name="Temperature (°C)" stroke={colors.cyan} strokeWidth={2} fill="url(#tempFill)" isAnimationActive={false} />
              <Line type="monotone" dataKey="humidity" name="Humidity (%)" stroke={colors.emerald} strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="normalizedLight" name="Light (lux ÷ 10)" stroke={colors.amber} strokeWidth={1.6} dot={false} isAnimationActive={false} />
              {chartData.filter((p) => p.anomaly_detected).map((p) => <ReferenceDot key={p.timestamp} x={p.time} y={p.temperature} r={4} fill={colors.red} stroke="var(--card)" strokeWidth={2} />)}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <div className="chart-bottom"><span><span className="tiny-dot" />{chartData.length} observations in view</span><span>Time (UTC) <ArrowUpRight size={12} /></span></div>
      </section>
      <section className="panel">
        <PanelHeading icon={<BrainCircuit size={16} />} title="Sampling decisions" side={<Badge tone="cyan">{policy === "ppo" ? "PPO POLICY" : "FIXED POLICY"}</Badge>} />
        <div className="chart-legend"><Legend tone="secondary">Chosen sampling interval</Legend></div>
        <div className="chart-surface">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 18, right: 20, left: -15, bottom: 0 }}>
              <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 5" vertical={false} />
              <XAxis dataKey="time" tick={{ fill: colors.muted, fontSize: 10 }} axisLine={false} tickLine={false} minTickGap={60} dy={10} />
              <YAxis domain={[0, 17]} ticks={[2, 5, 15]} tickFormatter={(v) => `${v}s`} tick={{ fill: colors.muted, fontSize: 11 }} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={tooltipStyle} />
              <Line type="stepAfter" dataKey="interval" name="Interval (s)" stroke={colors.emerald} strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div className="decision-key"><span><i className="tone-emerald" />15s <small>Sleep</small></span><span><i className="tone-amber" />5s <small>Observe</small></span><span><i className="tone-red" />2s <small>Alert</small></span></div>
      </section>
    </div>
    <section className="panel log-panel">
      <PanelHeading icon={<Cpu size={17} />} title="Telemetry & Decision Log" side={<button className="small-button download-button" onClick={() => downloadCSV().catch((err) => setError(err instanceof Error ? err.message : "CSV export failed."))}><ArrowDownToLine size={14} />Download CSV</button>} />
      <div className="log-meta"><span><span className="tiny-dot" />{streaming ? "Receiving packets" : "Reception paused"}<span className="note-divider">/</span>Latest 15 observations</span><span className="mono">{packets.length} packets buffered</span></div>
      <div className="table-scroll">
        <table>
          <thead><tr>{["Timestamp (UTC)", "Temp (°C)", "Humidity (%)", "Light (lux)", "Voltage (V)", "Battery (%)", "Uncertainty", "Interval", "Status"].map((label) => <th key={label}>{label}</th>)}</tr></thead>
          <tbody>
            {packets.slice(-15).reverse().map((p, i) => (
              <tr key={`${p.timestamp}-${i}`} className={p.anomaly_detected ? "anomaly-row" : i === 0 ? "latest-row" : ""}>
                <td className="timestamp-cell">{i === 0 && <span className="tiny-dot" />}{time(p.timestamp)}</td>
                <td>{p.temperature.toFixed(2)}</td>
                <td>{p.humidity.toFixed(2)}</td>
                <td>{p.light.toFixed(1)}</td>
                <td>{p.voltage.toFixed(2)}</td>
                <td>{p.battery.toFixed(1)}</td>
                <td><span className={`uncertainty-dot ${p.uncertainty > .65 ? "tone-red" : "tone-cyan"}`} />{p.uncertainty.toFixed(3)}</td>
                <td><Badge tone={p.sampling_interval_ms === 15000 ? "emerald" : p.sampling_interval_ms === 2000 ? "red" : "amber"}>{p.sampling_interval_ms / 1000}s</Badge></td>
                <td><span className={p.anomaly_detected ? "text-destructive" : "muted"}>{p.anomaly_detected ? "● Anomaly" : "Normal"}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="table-footer"><span>Showing last {Math.min(15, packets.length)} of {packets.length} buffered packets</span><span><ShieldCheck size={12} />Validated telemetry schema</span></div>
    </section>
  </>;
}

function Sensor({ icon, name, value, unit, tone }: { icon: ReactNode; name: string; value: string; unit: string; tone: string }) {
  return <div className="sensor"><span className={`tone-${tone}`}>{icon}</span><span>{name}</span><strong>{value}<small>{unit}</small></strong></div>;
}

function Legend({ children, tone }: { children: ReactNode; tone: string }) {
  return <span className="legend-item"><i className={`tone-${tone}`} />{children}</span>;
}

export function BenchmarksDashboard({ data, error, loading }: { data: BenchmarksData | undefined; error: string | undefined; loading: boolean }) {
  if (loading) return <div className="panel"><p>Loading offline benchmark results from backend...</p></div>;
  if (error || !data) return <div className="error-banner" role="alert"><TriangleAlert size={16} />{error || "Unable to load benchmark data from http://localhost:8000/api/benchmarks."}</div>;
  return <>
    <div className="page-intro">
      <div><h1>Offline Benchmarks</h1></div>
      <Badge>{data.dataset} · {data.test_samples} test rows</Badge>
    </div>
    <section className="panel benchmark-summary">
      <PanelHeading icon={<FlaskConical size={17} />} title="Strategy comparison" side={<Badge>ENERGY BUDGET · {data.reference_budget_pct}%</Badge>} />
      <div className="table-scroll">
        <table>
          <thead><tr><th>Sampling strategy</th><th>Battery used (%)</th><th>Reconstruction error (MSE) ↓</th><th>Anomaly recall (%) ↑</th><th>Avg detection delay (s) ↓</th></tr></thead>
          <tbody>
            {data.summary.map((row) => (
              <tr key={row.strategy} className={row.strategy.includes("PPO") ? "best-row" : ""}>
                <td><span className="strategy-name">{row.strategy.includes("PPO") ? <BrainCircuit size={16} /> : row.strategy.includes("Threshold") ? <Waves size={16} /> : <Timer size={16} />}{row.strategy}</span></td>
                <td>{row.battery.toFixed(1)}%</td>
                <td>{row.mse.toFixed(4)}</td>
                <td>{row.recall.toFixed(1)}%</td>
                <td>{row.delay.toFixed(2)}s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
    <div className="benchmark-charts">
      <section className="panel">
        <PanelHeading icon={<Zap size={17} />} title="Energy vs. accuracy trade-off" subtitle="Measured on held-out test split · lower reconstruction error is better" />
        <div className="chart-legend"><Legend tone="muted">Periodic</Legend><Legend tone="amber">Uncertainty-threshold</Legend><Legend tone="secondary">RL Controller (PPO)</Legend></div>
        <div className="benchmark-chart">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data.tradeoff_curve} margin={{ left: 0, right: 24, top: 20, bottom: 20 }}>
              <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 5" vertical={false} />
              <XAxis dataKey="budget" tickFormatter={(v) => `${v}%`} tick={{ fill: colors.muted, fontSize: 12 }} axisLine={false} tickLine={false} label={{ value: "Energy budget (battery %)", position: "insideBottom", offset: -15, fill: colors.muted, fontSize: 11 }} />
              <YAxis tick={{ fill: colors.muted, fontSize: 11 }} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={tooltipStyle} />
              <Line isAnimationActive={false} dataKey="periodic" name="Periodic MSE" stroke={colors.muted} strokeWidth={2} />
              <Line isAnimationActive={false} dataKey="threshold" name="Threshold MSE" stroke={colors.amber} strokeWidth={2} />
              <Line isAnimationActive={false} dataKey="ppo" name="PPO MSE" stroke={colors.emerald} strokeWidth={2.5} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>
      <section className="panel">
        <PanelHeading icon={<ShieldCheck size={17} />} title="Anomaly recall across budgets" subtitle={`Measured across ${data.synthetic_anomalies} synthetic anomalies · higher recall is better`} />
        <div className="chart-legend"><Legend tone="muted">Periodic</Legend><Legend tone="amber">Uncertainty-threshold</Legend><Legend tone="secondary">RL Controller (PPO)</Legend></div>
        <div className="benchmark-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data.recall_curve} margin={{ left: -15, right: 15, top: 20, bottom: 20 }}>
              <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 5" vertical={false} />
              <XAxis dataKey="budget" tick={{ fill: colors.muted, fontSize: 12 }} axisLine={false} tickLine={false} />
              <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} tick={{ fill: colors.muted, fontSize: 11 }} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "var(--muted)" }} />
              <Bar isAnimationActive={false} dataKey="periodic" name="Periodic recall" fill={colors.muted} radius={[3, 3, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="threshold" name="Threshold recall" fill={colors.amber} radius={[3, 3, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="ppo" name="PPO recall" fill={colors.emerald} radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  </>;
}
