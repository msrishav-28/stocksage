import { useState, type ReactNode } from "react";
import { type Result, stamp } from "./api";
export function Audit({
  run,
  names,
  percent,
}: {
  run: Result;
  names: Record<string, string>;
  percent: (n: number) => string;
}) {
  const {
    forecast,
    metrics: { models, pbo },
    provenance,
  } = run;
  const symbols = Array.from(new Set(forecast.forecasts.map((f) => f.symbol)));
  const [ticker, choose] = useState(symbols[0]);
  const [model, select] = useState("zero");
  const { calibration: cal, seed_stability: stability } = models[model];
  const [index, inspect] = useState<number>();
  const cursor = index ?? (cal?.rolling.length ?? 0) - 1;
  const row = cal?.rolling[cursor];
  return (
    <>
      <section className="card">
        <h2>Next-session forecasts</h2>
        <p>
          Snapshot at the close of {forecast.asof_session_close}. Ranges are
          estimated 10th to 90th percentiles for the following open-to-close
          return. These historical estimates can miss the actual outcome.
        </p>
        <label>
          Ticker
          <select value={ticker} onChange={(e) => choose(e.target.value)}>
            {symbols.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </label>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Estimate</th>
              <th>Range</th>
            </tr>
          </thead>
          <tbody>
            {forecast.forecasts
              .filter((f) => f.symbol === ticker)
              .map((f) => (
                <tr key={f.model}>
                  <th>{names[f.model] ?? f.model}</th>
                  <td>{percent(f.prediction)}</td>
                  <td>
                    {percent(f.q10)} to {percent(f.q90)}
                  </td>
                </tr>
              ))}
          </tbody>
        </table>
      </section>
      <section className="card">
        <h2>Adaptive interval calibration</h2>
        <p>
          Coverage measures how often outcomes fall within the range. Wider
          ranges and missed outcomes increase the interval score. Lower scores
          are better.
        </p>
        <label>
          Calibration model
          <select
            value={model}
            onChange={(e) => {
              select(e.target.value);
              inspect(undefined);
            }}
          >
            {Object.keys(models).map((k) => (
              <option key={k} value={k}>
                {names[k] ?? k}
              </option>
            ))}
          </select>
        </label>
        {cal && cal.n > 0 ? (
          <>
            <p>Across {cal.n} calibrated observations</p>
            <div className="stats">
              <div>
                <small>Coverage</small>
                <strong>{percent(cal.coverage_80)}</strong>
              </div>
              <div>
                <small>Mean width</small>
                <strong>{percent(cal.mean_interval_width)}</strong>
              </div>
              <div>
                <small>Interval score</small>
                <strong>{percent(cal.interval_score_80)}</strong>
              </div>
            </div>
            {row && (
              <>
                <p aria-live="polite">
                  {cal?.rolling_sessions}-session window ending {row.date} ·
                  Coverage {percent(row.coverage_80)} · Width{" "}
                  {percent(row.mean_interval_width)} · Score{" "}
                  {percent(row.interval_score_80)}
                </p>
                {cal.rolling.length > 1 && (
                  <label>
                    Rolling window
                    <input
                      type="range"
                      min={0}
                      max={cal.rolling.length - 1}
                      value={cursor}
                      aria-valuetext={row.date}
                      onChange={(e) => inspect(Number(e.target.value))}
                    />
                  </label>
                )}
              </>
            )}
          </>
        ) : (
          <p>Adaptive estimates unavailable for this sample.</p>
        )}
        {stability && (
          <p>
            Average absolute error varied by {percent(stability.mae_range)}{" "}
            across {stability.seeds.length} random seeds.
          </p>
        )}
        {pbo && (
          <details>
            <summary>Probability of backtest overfitting</summary>
            <p>
              {pbo.probability === null
                ? "Unavailable"
                : percent(pbo.probability)}{" "}
              · {pbo.reason}
            </p>
          </details>
        )}
      </section>
      {provenance && (
        <section className="card">
          <h2>Data provenance</h2>
          <p>
            {provenance.data.source} · {provenance.input_rows.toLocaleString()}{" "}
            rows · {provenance.data.adjustment.replaceAll("_", " ")}
          </p>
          <p>Retrieved {stamp(provenance.data.retrieved_at)}</p>
          {Object.entries(provenance.data.quality ?? {}).map(([symbol, q]) => (
            <article key={symbol}>
              <b>
                {symbol} / {q.latest_session}
              </b>
              <p>
                Latest close{" "}
                {q.latest_close.toLocaleString(undefined, {
                  maximumSignificantDigits: 10,
                })}{" "}
                / Volume {q.latest_volume.toLocaleString()}
              </p>
              <p>
                {q.anomaly_flags.length
                  ? "Review: " +
                    q.anomaly_flags
                      .map((flag) => flag.replaceAll("_", " "))
                      .join(", ")
                  : "No anomalies flagged for this snapshot."}
              </p>
            </article>
          ))}
          <p>{provenance.data.limitations}</p>
          <details>
            <summary>Verification fingerprints</summary>
            <p>Dataset SHA-256</p>
            <code>{provenance.data.sha256}</code>
            <p>Source code SHA-256</p>
            <code>{provenance.source_sha256}</code>
          </details>
        </section>
      )}
    </>
  );
}

function Link({ url, children }: { url: string; children: ReactNode }) {
  return /^https:\/\//i.test(url) ? (
    <a href={url} rel="noreferrer" target="_blank">
      {children}
    </a>
  ) : (
    <span>{children}</span>
  );
}

export function Context({ data }: { data: NonNullable<Result["context"]> }) {
  return (
    <section className="card">
      <h2>Market context · {data.symbol}</h2>
      <p>
        As of {stamp(data.asof_utc)} · Retrieved {stamp(data.retrieved_at)}
      </p>
      <p>
        These observations are separate from the return models. Headline
        sentiment is a text label and can misread tone.
      </p>
      <h3>News & sentiment</h3>
      <p>
        <Link url={data.news.url}>{data.news.source}</Link> ·{" "}
        {data.news.status.replaceAll("_", " ")}
      </p>
      <p>{data.news.summary}</p>
      {data.news.items.map((item, i) => (
        <article key={i}>
          <Link url={item.url}>{item.title}</Link>
          <p>
            {item.source} · {stamp(item.published_at)} · {item.sentiment}
          </p>
        </article>
      ))}
      {(["fundamentals", "macro"] as const).map((k) => {
        const group = data[k];
        return (
          <div key={k}>
            <h3>
              {k === "macro"
                ? "Macroeconomic indicators"
                : "Company fundamentals"}
            </h3>
            <p>
              <Link url={group.url}>{group.source}</Link> ·{" "}
              {group.status.replaceAll("_", " ")}
            </p>
            <p>{group.summary}</p>
            {group.items.map((f, i) => (
              <article key={i}>
                <Link url={f.url}>{f.label}</Link>
                <p>
                  {f.value.toLocaleString(undefined, {
                    maximumSignificantDigits: 12,
                  })}{" "}
                  {f.unit} · {f.date}
                </p>
              </article>
            ))}
          </div>
        );
      })}
    </section>
  );
}
