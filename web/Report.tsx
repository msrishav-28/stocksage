import { Audit, Context } from "./Audit";
import { Series } from "./Series";
import { useState } from "react";
import { Download } from "lucide-react";
import { title, stamp, type Result } from "./api";
const percent = (n: number) =>
  Number.isFinite(n) ? (n * 100).toFixed(3) + "%" : "Unavailable";
const names: Record<string, string> = {
  zero: "Zero return",
  cross_sectional_ridge: "Cross-sectional ridge",
  train_mean: "Training mean",
  ridge: "Ridge",
  hist_gradient_boosting: "Gradient boosting",
};
const scores = {
  mae: "Mean absolute error",
  rmse: "Root mean square error",
  coverage_80: "80% interval coverage",
};
export function Report({
  run,
  benchmark = false,
}: {
  run: Result;
  benchmark?: boolean;
}) {
  const [metric, setMetric] = useState<keyof typeof scores>("mae");
  const [regime, setRegime] = useState("overall");
  const [cost, setCost] = useState(run.request.cost_bps);
  const {
    metrics: { models },
    structured_report: report,
    request,
  } = run;
  const ordered = Object.entries(models).sort(
    ([a], [b]) => Number(b === "zero") - Number(a === "zero"),
  );
  const bars = ordered.map(([key, m]) => ({
    key,
    score:
      regime === "overall"
        ? m.overall
        : regime.startsWith("s:")
          ? m.by_symbol[regime.slice(2)]
          : regime.startsWith("f:")
            ? m.by_fold[regime.slice(2)]
            : run.diagnostics.volatility_regimes[regime]?.[key],
  }));
  const max =
    metric === "coverage_80"
      ? 1
      : Math.max(0, ...bars.map((b) => b.score?.[metric] ?? 0));
  const costs = Object.values(models.zero.long_cash)
    .map((c) => c.cost_bps_per_side)
    .sort((a, b) => a - b);
  return (
    <>
      <small>
        {request.provider} · {stamp(run.created_at)}
      </small>
      <h1>{title(run)}</h1>
      <p>
        {request.start && request.start + " to " + request.end + " · "}
        {request.query}
      </p>
      <div className="stats">
        {[
          ["Test observations", models.zero.overall.n.toLocaleString()],
          ["Baseline error", percent(models.zero.overall.mae)],
          ["Test windows", Object.keys(models.zero.by_fold).length],
        ].map(([label, v]) => (
          <div key={label}>
            <small>{label}</small>
            <strong>{v}</strong>
          </div>
        ))}
      </div>
      <section className="note">
        <div>
          <small>Finding</small>
          <h2>{report.executive_finding}</h2>
          {request.provider === "synthetic" && (
            <p>
              Simulated prices only. This experiment cannot establish market
              performance.
            </p>
          )}
        </div>
      </section>
      <section className="card">
        <h2>Historical forecast quality</h2>
        <div className="pair">
          <label>
            Measure
            <select
              value={metric}
              onChange={(e) => setMetric(e.target.value as keyof typeof scores)}
            >
              {Object.entries(scores).map(([key, name]) => (
                <option key={key} value={key}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Observation group
            <select value={regime} onChange={(e) => setRegime(e.target.value)}>
              <option value="overall">All observations</option>
              <optgroup label="Ticker">
                {Object.keys(models.zero.by_symbol).map((k) => (
                  <option key={k} value={"s:" + k}>
                    {k}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Sequential test windows">
                {Object.keys(models.zero.by_fold).map((k) => (
                  <option key={k} value={"f:" + k}>
                    Fold {k}
                  </option>
                ))}
              </optgroup>
              <option value="low_vol">Lower volatility</option>
              <option value="high_vol">Higher volatility</option>
            </select>
          </label>
        </div>
        <p>
          {metric === "coverage_80"
            ? "Share of outcomes within the predicted interval. Target coverage is 80%."
            : "Lower errors indicate closer predictions."}
        </p>
        <div aria-live="polite">
          {bars.map(({ key, score }) => (
            <div className="bar" key={key}>
              <span>{names[key] ?? key}</span>
              <progress
                aria-hidden="true"
                max={max || 1}
                value={score?.[metric] ?? 0}
              />
              <b>{score && score.n > 0 ? percent(score[metric]) : "No data"}</b>
            </div>
          ))}
        </div>
        <details>
          <summary>Uncertainty in the overall comparison</summary>
          <p>
            95% bootstrap intervals for the difference in average absolute error
            versus zero return. Negative values favor the model. Short samples
            can give misleadingly narrow intervals.
          </p>
          {ordered.map(([key, m]) => (
            <p key={key}>
              {names[key]} ·{" "}
              {m.paired_mae_vs_zero.ci95.map(percent).join(" to ")}
            </p>
          ))}
        </details>
      </section>
      <Series benchmark={benchmark} run={run} names={names} />
      <section className="card">
        <h2>Simulated returns after costs</h2>
        <label>
          Cost per side
          <select
            value={cost}
            onChange={(e) => setCost(Number(e.target.value))}
          >
            {costs.map((c) => (
              <option key={c} value={c}>
                {c} basis points
              </option>
            ))}
          </select>
        </label>
        <p>
          The simulation takes a position for the day only when predicted return
          exceeds round-trip costs. Otherwise the allocation stays in cash.
        </p>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Active share</th>
              <th>Net return</th>
            </tr>
          </thead>
          <tbody>
            {ordered.map(([key, m]) => {
              const v = Object.values(m.long_cash).find(
                (c) => c.cost_bps_per_side === cost,
              );
              return (
                <tr key={key}>
                  <th>{names[key]}</th>
                  <td>{v ? percent(v.active_fraction) : "—"}</td>
                  <td>{v ? percent(v.net_compound_return) : "—"}</td>
                </tr>
              );
            })}
            {Object.values(run.metrics.always_long_intraday ?? {})
              .filter((row) => row.cost_bps_per_side === cost)
              .map((row) => (
                <tr key="always">
                  <th>Always invested intraday</th>
                  <td>{percent(row.active_fraction)}</td>
                  <td>{percent(row.net_compound_return)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </section>
      <Audit run={run} names={names} percent={percent} />
      {run.context && <Context data={run.context} />}
      <section className="card">
        <h2>Evidence & limitations</h2>
        {[...report.limitations, ...report.abstentions].map((t, i) => (
          <p key={i}>{t}</p>
        ))}
        {report.numeric_claims.map((v, i) => (
          <details key={i}>
            <summary>
              {v.claim_text.replace(
                /cross_sectional_ridge|hist_gradient_boosting|train_mean|ridge|zero/g,
                (key) => names[key],
              )}
            </summary>
            <p>{v.claimed_value}</p>
            <code>
              {v.source_artifact} · {v.json_path}
            </code>
          </details>
        ))}
        {report.filing_citations.map((c, i) => {
          const f = run.edgar_snapshots
            ?.flatMap((s) => s.filings)
            .find((f) => f.accession_number === c.accession_number);
          return (
            <details key={i}>
              <summary>
                {c.section} · {c.accession_number}
              </summary>
              <p>{c.summary}</p>
              {f && (
                <>
                  <p>
                    {f.form_type} · Accepted {stamp(f.accepted_datetime_utc)}
                  </p>
                  {f.snippets
                    .filter((s) => s.section === c.section)
                    .map((s, j) => (
                      <blockquote key={j}>{s.text}</blockquote>
                    ))}
                  {f.source_url.startsWith("https://www.sec.gov/") && (
                    <a href={f.source_url} target="_blank" rel="noreferrer">
                      Open SEC filing
                    </a>
                  )}
                </>
              )}
            </details>
          );
        })}
      </section>
      {!benchmark && (
        <section className="card">
          <h2>Downloads</h2>
          <div className="downloads">
            {run.artifacts.map((name) => (
              <a
                key={name}
                download
                href={
                  "/v1/runs/" +
                  encodeURIComponent(run.run_id) +
                  "/files/" +
                  encodeURIComponent(name)
                }
              >
                <Download size={16} />
                {name}
              </a>
            ))}
          </div>
        </section>
      )}
    </>
  );
}
