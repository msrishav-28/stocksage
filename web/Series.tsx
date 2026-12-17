import { useState, useEffect } from "react";
import { api, message, type Result } from "./api";
type Point = { date: string; actual: number; prediction: number };
type History = { points: Point[]; truncated: boolean };

export function Series({
  run,
  names,
  benchmark,
}: {
  run: Result;
  benchmark?: boolean;
  names: Record<string, string>;
}) {
  const symbols = Array.from(
    new Set(run.forecast.forecasts.map((f) => f.symbol)),
  );
  const [symbol, setSymbol] = useState(symbols[0]);
  const [model, setModel] = useState("ridge");
  const [retry, setRetry] = useState(0);
  const path =
    (benchmark ? "benchmark" : "runs/" + encodeURIComponent(run.run_id)) +
    "/series?" +
    new URLSearchParams({ symbol, model });
  return (
    <section className="card">
      <h2>Daily returns</h2>
      <p>
        Compare actual open-to-close returns with forecasts made from earlier
        sessions.
      </p>
      <div className="pair">
        <label>
          Company
          <select value={symbol} onChange={(e) => setSymbol(e.target.value)}>
            {symbols.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </label>
        <label>
          Forecast model
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            {Object.keys(run.metrics.models).map((m) => (
              <option key={m} value={m}>
                {names[m] ?? m}
              </option>
            ))}
          </select>
        </label>
      </div>
      <Plot
        key={path + retry}
        path={path}
        retry={() => setRetry((v) => v + 1)}
      />
    </section>
  );
}
function Plot({ path, retry }: { path: string; retry: () => void }) {
  const [data, setData] = useState<History>();
  const [error, setError] = useState("");
  const [cursor, setCursor] = useState<number>();
  useEffect(() => {
    let active = true;
    api<History>(path)
      .then((v) => {
        if (active) setData(v);
      })
      .catch((e) => {
        if (active) setError(message(e));
      });
    return () => {
      active = false;
    };
  }, [path]);
  if (error)
    return (
      <div role="alert">
        {error}
        <button onClick={retry}>Retry chart</button>
      </div>
    );
  if (!data) return <p role="status">Loading sessions…</p>;
  const { points, truncated } = data;
  if (!points.length) return <p>No sessions available.</p>;
  const last = points.length - 1;
  const chosen = cursor ?? last;
  const point = points[chosen];
  const max = Math.max(
    0.0001,
    ...points.flatMap((p) => [Math.abs(p.actual), Math.abs(p.prediction)]),
  );
  const x = (i: number) => (last ? (i / last) * 700 : 350);
  const y = (v: number) => 100 - (v * 94) / max;
  const fmt = (v: number) => (100 * v).toFixed(3) + "%";
  const label =
    point.date +
    " · Actual " +
    fmt(point.actual) +
    " · Forecast " +
    fmt(point.prediction);
  return (
    <>
      {truncated && <p>Showing the latest {points.length} sessions.</p>}
      <div className="readout" aria-live="polite">
        <b>{point.date}</b>
        <span>Actual {fmt(point.actual)}</span>
        <span>Forecast {fmt(point.prediction)}</span>
      </div>
      <div className="plot">
        <div>
          <span>{fmt(max)}</span>
          <span>0%</span>
          <span>{fmt(-max)}</span>
        </div>
        <svg
          viewBox="0 0 700 200"
          preserveAspectRatio="none"
          role="img"
          aria-label="Actual and predicted returns. Use the slider below to inspect sessions."
          onPointerMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            setCursor(
              Math.min(
                last,
                Math.max(
                  0,
                  Math.round(((e.clientX - r.left) * last) / r.width),
                ),
              ),
            );
          }}
        >
          <path d="M0 6h700 M0 100h700 M0 194h700" stroke="#ccd7ce" />
          <path d={`M${x(chosen)} 0v200`} stroke="#83958a" />
          {(["actual", "prediction"] as const).map((key) => (
            <g
              key={key}
              stroke={key === "actual" ? "#14634f" : "#ad5313"}
              fill="white"
            >
              <polyline
                fill="none"
                strokeWidth={2}
                vectorEffect="non-scaling-stroke"
                points={points
                  .map((p, i) => [x(i), y(p[key])].join(","))
                  .join(" ")}
              />
              <circle cx={x(chosen)} cy={y(point[key])} r="4" strokeWidth="2" />
            </g>
          ))}
        </svg>
        {last > 0 && (
          <input
            type="range"
            min="0"
            max={last}
            value={chosen}
            aria-label="Session"
            aria-valuetext={label}
            onChange={(e) => setCursor(Number(e.target.value))}
          />
        )}
        <footer>
          <span>{points[0].date}</span>
          <span>{points[last].date}</span>
        </footer>
      </div>
    </>
  );
}
