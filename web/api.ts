export type User = {
  username: string;
  providers: string[];
  llm: boolean;
  filings: boolean;
  context: boolean;
};
export type Analysis = {
  query: string;
  symbols: string[];
  start?: string;
  end?: string;
  provider: string;
  cost_bps: number;
  use_llm: boolean;
  filings: boolean;
  context: boolean;
  align_calendar: boolean;
};
export type Run = {
  run_id: string;
  status: "QUEUED" | "RUNNING" | "FAILED" | "COMPLETED";
  created_at: string;
  request: Analysis;
  error: string | null;
};
type Period = {
  coverage_80: number;
  mean_interval_width: number;
  interval_score_80: number;
};
type ContextGroup<T> = {
  status: string;
  source: string;
  url: string;
  summary: string;
  items: T[];
};
type Fact = {
  label: string;
  unit: string;
  value: number;
  date: string;
  url: string;
};
type Context = {
  asof_utc: string;
  retrieved_at: string;
  symbol: string;
  news: ContextGroup<{
    title: string;
    url: string;
    published_at: string;
    sentiment: string;
    source: string;
  }>;
  fundamentals: ContextGroup<Fact>;
  macro: ContextGroup<Fact>;
};
type Scores = { mae: number; rmse: number; n: number; coverage_80: number };
type Filing = {
  accession_number: string;
  source_url: string;
  form_type: string;
  accepted_datetime_utc: string;
  snippets: { section: string; text: string }[];
};
export type Result = Run & {
  forecast: {
    asof_session_close: string;
    forecasts: {
      symbol: string;
      model: string;
      prediction: number;
      q10: number;
      q90: number;
    }[];
  };
  context?: Context;
  provenance?: {
    source_sha256: string;
    created_at: string;
    input_rows: number;
    data: {
      quality?: Record<
        string,
        {
          latest_session: string;
          latest_close: number;
          latest_volume: number;
          anomaly_flags: string[];
        }
      >;
      source: string;
      sha256: string;
      retrieved_at: string;
      adjustment: string;
      limitations: string;
    };
  };
  metrics: {
    always_long_intraday?: Result["metrics"]["models"][string]["long_cash"];
    pbo?: { probability: number | null; reason: string };
    models: Record<
      string,
      {
        overall: Scores;
        by_fold: Record<string, Scores>;
        by_symbol: Record<string, Scores>;
        calibration?:
          | (Period & {
              n: number;
              rolling_sessions: number;
              rolling: (Period & { date: string })[];
            })
          | null;
        seed_stability?: { seeds: number[]; mae: number[]; mae_range: number };
        paired_mae_vs_zero: { ci95: number[] };
        long_cash: Record<
          string,
          {
            cost_bps_per_side: number;
            active_fraction: number;
            net_compound_return: number;
          }
        >;
      }
    >;
  };
  diagnostics: { volatility_regimes: Record<string, Record<string, Scores>> };
  structured_report: {
    executive_finding: string;
    limitations: string[];
    abstentions: string[];
    numeric_claims: {
      claim_text: string;
      claimed_value: string | number;
      source_artifact: string;
      json_path: string;
    }[];
    filing_citations: {
      accession_number: string;
      section: string;
      summary: string;
    }[];
  };
  edgar_snapshots?: { filings: Filing[] }[];
  artifacts: string[];
};
export class RequestError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}
export async function api<T>(
  path: string,
  body?: unknown,
  key?: string,
): Promise<T> {
  const res = await fetch("/v1/" + path, {
    signal: AbortSignal.timeout(20000),
    cache: "no-store",
    ...(body !== undefined
      ? {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-StockSage": "1",
            ...(key ? { "Idempotency-Key": key } : {}),
          },
          body: JSON.stringify(body),
        }
      : {}),
  });
  if (!res.ok) {
    const data = await res.json().catch(() => null);
    throw new RequestError(
      typeof data?.detail === "string"
        ? data.detail
        : "Request failed (" + res.status + ")",
      res.status,
    );
  }
  return res.status === 204 ? (undefined as T) : res.json();
}
export const message = (e: unknown) =>
  e instanceof RequestError
    ? e.message
    : "Could not reach StockSage. Check your connection and try again.";
export const title = (run: Run) =>
  run.request.provider === "synthetic"
    ? "Synthetic sample"
    : run.request.symbols.join(", ");
const failures: Record<string, string> = {
  INSUFFICIENT_HISTORY:
    "Choose a wider date range. At least 280 shared trading sessions are required.",
  CALENDAR_MISMATCH:
    "Trading dates differ. Run each ticker separately or choose shared dates.",
  PROVIDER_RATE_LIMITED:
    "The data provider is limiting requests. Try again later.",
  PROVIDER_NOT_FOUND:
    "No prices were returned. Check the ticker and trading dates.",
  NETWORK_ERROR: "The provider could not be reached. Try again later.",
  ADVICE_REFUSED:
    "Trading recommendations are outside this research tool. Compare historical errors or simulated returns instead.",
  CONFLICTING_COSTS:
    "Use the same cost in your question and the trading cost field.",
  WORKER_INTERRUPTED:
    "The service restarted. Start a new analysis to try again.",
};
export const failureMessage = (code: string | null) =>
  (code && failures[code]) ||
  `Analysis stopped (${code || "unknown error"}). No report was published.`;
export const stamp = (date: string) =>
  new Date(date).toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
