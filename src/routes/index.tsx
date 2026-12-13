import { useEffect, useState } from "react";
import { createFileRoute, Link } from "@tanstack/react-router";
import { queryOptions, useQuery } from "@tanstack/react-query";
import { Activity, Bluetooth, FlaskConical, Moon, Radio, Sun } from "lucide-react";
import { z } from "zod";
import { LiveDashboard, BenchmarksDashboard } from "@/components/dashboard/dashboard";
import { getBenchmarks } from "@/services/api";
import { applyTheme, getStoredTheme, type Theme } from "@/lib/theme";

const benchmarkOptions = queryOptions({ queryKey: ["benchmarks"], queryFn: getBenchmarks, staleTime: 60000, retry: 1 });
export const Route = createFileRoute("/")({
  validateSearch: z.object({ tab: z.string().optional() }),
  head: () => ({ meta: [
    { title: "EcoSense · Environmental Monitoring" },
    { name: "description", content: "Monitor environmental sensor telemetry, adaptive sampling, battery health, and benchmark comparisons." },
    { property: "og:title", content: "EcoSense · Environmental Monitoring" },
    { property: "og:description", content: "A production dashboard for environmental telemetry and adaptive sensor sampling." },
    { property: "og:type", content: "website" },
    { name: "twitter:card", content: "summary" },
  ] }),
  component: Index,
});

function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>("light");
  useEffect(() => setTheme(getStoredTheme()), []);
  function toggleTheme() {
    const next = theme === "light" ? "dark" : "light";
    applyTheme(next);
    setTheme(next);
  }
  return <button className="theme-toggle" type="button" onClick={toggleTheme} aria-label={theme === "light" ? "Switch to dark mode" : "Switch to light mode"} title={theme === "light" ? "Switch to dark mode" : "Switch to light mode"}>
    {theme === "light" ? <Moon size={17} /> : <Sun size={17} />}
  </button>;
}

function Index() {
  const { tab } = Route.useSearch();
  const { data, isLoading, error } = useQuery(benchmarkOptions);
  const [connected, setConnected] = useState(false);
  const offline = tab === "benchmarks";
  return <div className="app-shell">
    <header className="app-header">
      <div className="brand"><Activity size={20} /><span className="brand-name">EcoSense</span></div>
      <nav className="top-nav" aria-label="Dashboard navigation">
        <Link to="/" search={{}} activeOptions={{ exact: true, includeSearch: true }} className={!offline ? "active" : ""} aria-current={!offline ? "page" : undefined}><Radio size={15} />Live Node & RL Controller</Link>
        <Link to="/" search={{ tab: "benchmarks" }} activeOptions={{ exact: true, includeSearch: true }} className={offline ? "active" : ""} aria-current={offline ? "page" : undefined}><FlaskConical size={15} />Offline Benchmarks</Link>
      </nav>
      <div className="header-actions">
        <span className={`connection-status ${connected ? "connected" : "disconnected"}`}><Bluetooth size={14} /><span className="tiny-dot" />{connected ? "BLE Connected" : "BLE Disconnected"}</span>
        <ThemeToggle />
      </div>
    </header>
    <main>{offline ? <BenchmarksDashboard data={data} loading={isLoading} error={error instanceof Error ? error.message : undefined} /> : <LiveDashboard connected={connected} onConnectedChange={setConnected} />}</main>
    <footer className="app-footer"><span>EcoSense environmental monitoring</span></footer>
  </div>;
}
