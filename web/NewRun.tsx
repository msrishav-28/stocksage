import { useState, useRef } from "react";
import { ArrowRight, FlaskConical } from "lucide-react";
import { api, message, RequestError, type User, type Analysis } from "./api";
const standard = "Which model has the lowest average prediction error?";
const today = () => new Date().toISOString().slice(0, 10);

export function NewRun({
  user,
  open,
  expire,
}: {
  user: User;
  open: (id: string) => void;
  expire: (reason: string) => void;
}) {
  const pending = useRef<{ body: string; key: string } | null>(null);
  const [startDate, from] = useState("");
  const [endDate, until] = useState("");
  const [provider, setProvider] = useState(user.providers[0]);
  const [ai, setAI] = useState(false);
  const [question, setQuestion] = useState(standard);
  const [tickers, setTickers] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const synthetic = provider === "synthetic";
  const symbols = synthetic
    ? []
    : tickers
        .trim()
        .toUpperCase()
        .split(/[\s,]+/);
  const assisted = !synthetic && ai;
  async function submit(data: FormData) {
    setError("");
    const start = String(data.get("start")),
      end = String(data.get("end"));
    if (
      symbols.length > 5 ||
      symbols.some((s) => !/^[A-Z0-9][A-Z0-9.^-]{0,14}$/.test(s)) ||
      new Set(symbols).size !== symbols.length
    ) {
      setError("Enter one to five distinct ticker symbols.");
      return;
    }
    if (
      !synthetic &&
      (end <= start || +new Date(end) - +new Date(start) > 7305 * 86400000)
    ) {
      setError("Choose an end after the start, within 20 years.");
      return;
    }
    const query = assisted ? question.trim() : standard;
    if (!query) {
      setError("Enter a research question.");
      return;
    }
    const request: Analysis = {
      query,
      symbols,
      provider,
      ...(synthetic ? {} : { start, end }),
      align_calendar: data.has("align"),
      cost_bps: Number(data.get("cost")),
      use_llm: assisted,
      filings: data.has("filings"),
      context: data.has("context"),
    };
    setBusy(true);
    try {
      const body = JSON.stringify(request);
      if (pending.current?.body !== body)
        pending.current = { body, key: crypto.randomUUID() };
      const res = await api<{ run_id: string }>(
        "analyze",
        request,
        pending.current.key,
      );
      open(res.run_id);
    } catch (e) {
      if (e instanceof RequestError && e.status === 401)
        expire("Session expired. Sign in again.");
      else setError(message(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <small>Research workspace</small>
      <h1>New analysis</h1>
      <p>
        Test next-session forecasts against a simple prediction of zero return.
      </p>
      <form
        className="card"
        onSubmit={(e) => {
          e.preventDefault();
          void submit(new FormData(e.currentTarget));
        }}
      >
        <fieldset disabled={busy}>
          {user.providers.includes("yfinance") && (
            <button
              type="button"
              className="preset"
              onClick={() => {
                const end = new Date(Date.now() - 86400000);
                until(end.toISOString().slice(0, 10));
                end.setUTCFullYear(end.getUTCFullYear() - 3);
                from(end.toISOString().slice(0, 10));
                setTickers("SPY, QQQ, IWM");
                setProvider("yfinance");
                setAI(false);
                setError("");
              }}
            >
              <span>
                <small>Quick setup · 3 years</small>Compare SPY, QQQ and IWM
              </span>
              <ArrowRight size={20} />
            </button>
          )}
          <div className="pair">
            <label>
              Data source
              <select
                value={provider}
                onChange={(e) => {
                  setProvider(e.target.value);
                  setAI(false);
                  setError("");
                }}
              >
                {user.providers.map((p) => (
                  <option key={p} value={p}>
                    {p === "synthetic" ? "Synthetic sample" : p}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Cost per side (basis points)
              <input
                name="cost"
                type="number"
                min="0"
                max="100"
                step="any"
                required
                defaultValue="10"
              />
            </label>
          </div>
          {synthetic ? (
            <div className="note">
              <FlaskConical size={20} />
              <div>
                <b>Offline experiment</b>
                <p>
                  300 simulated sessions for SYN0. This tests the workflow
                  without market data or AI charges.
                </p>
              </div>
            </div>
          ) : (
            <>
              <label>
                Ticker symbols
                <input
                  value={tickers}
                  onChange={(e) => setTickers(e.target.value)}
                  placeholder="e.g. AAPL, MSFT"
                  required
                  maxLength={90}
                />
              </label>
              <div className="pair">
                <label>
                  Start date
                  <input
                    name="start"
                    value={startDate}
                    onChange={(e) => from(e.target.value)}
                    type="date"
                    required
                    min="1900-01-01"
                    max={today()}
                  />
                </label>
                <label>
                  End date
                  <input
                    name="end"
                    value={endDate}
                    onChange={(e) => until(e.target.value)}
                    type="date"
                    required
                    min="1900-01-01"
                    max={today()}
                  />
                </label>
              </div>
              <p>
                Select at least 280 trading sessions. Data availability depends
                on the provider.
              </p>
              {symbols.length > 1 ? (
                <label className="check">
                  <input key="align" type="checkbox" name="align" />
                  Use only shared trading dates, recording any exclusions
                </label>
              ) : (
                user.filings && (
                  <label className="check">
                    <input key="filings" type="checkbox" name="filings" />
                    Include SEC filings for this US company
                  </label>
                )
              )}
              {user.context && symbols.length === 1 && (
                <label className="check">
                  <input type="checkbox" name="context" />
                  Include news, headline sentiment, fundamentals and macro data
                  for {symbols[0] || "the first ticker"} when available
                </label>
              )}
              {user.llm && (
                <label className="check">
                  <input
                    type="checkbox"
                    checked={ai}
                    onChange={(e) => setAI(e.target.checked)}
                  />
                  Use AI research (sends research inputs to the AI provider and
                  may incur charges)
                </label>
              )}
            </>
          )}
          {assisted ? (
            <label>
              Research question
              <textarea
                maxLength={500}
                required
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
              />
            </label>
          ) : (
            <div className="question">
              <small>Research question</small>
              <h2>{standard}</h2>
            </div>
          )}
          {error && <p role="alert">{error}</p>}
          <button disabled={!provider}>
            {busy ? "Submitting…" : "Run analysis"}
            <ArrowRight size={18} />
          </button>
        </fieldset>
      </form>
      <p>
        Research only. Historical results cannot establish future performance.
      </p>
    </>
  );
}
