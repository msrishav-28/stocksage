import { useCallback, useEffect, useState } from "react";
import {
  ArrowRight,
  ChartNoAxesCombined,
  History,
  LogOut,
  Plus,
  RefreshCw,
} from "lucide-react";
import {
  api,
  message,
  failureMessage,
  RequestError,
  stamp,
  title,
  type User,
  type Run,
  type Result,
} from "./api";
import { NewRun } from "./NewRun";
import { Report } from "./Report";

function Brand() {
  return (
    <div className="brand">
      <ChartNoAxesCombined size={32} />
      StockSage
    </div>
  );
}

function Landscape() {
  return (
    <svg
      className="land"
      viewBox="0 0 800 490"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <circle cx="530" cy="174" r="95" fill="#ffd89a" />
      {Array.from({ length: 48 }, (_, i) => (
        <path
          key={i}
          fill="#102f31"
          stroke="#7de1b4"
          strokeOpacity={0.9 - i * 0.013}
          strokeWidth={1.25}
          d={`M-10 ${180 + i * 6} C170 ${-110 + i * 14},230 ${360 + i * 2},395 ${206 + i * 6} S670 ${269 + i * 6},810 ${48 + i * 9} V520 H-10 Z`}
        />
      ))}
    </svg>
  );
}

function Benchmark({ back }: { back: () => void }) {
  const [data, setData] = useState<Result>();
  const [error, setError] = useState("");
  useEffect(() => {
    api<Result>("benchmark")
      .then(setData)
      .catch((e) => setError(message(e)));
  }, []);
  return (
    <>
      <header>
        <Brand />
        <button className="plain" onClick={back}>
          Back to sign in
        </button>
      </header>
      <main className="content benchmark">
        <small>Public benchmark · Read only</small>
        {error ? (
          <p role="alert">{error}</p>
        ) : data ? (
          <Report run={data} benchmark />
        ) : (
          <p role="status">Opening benchmark…</p>
        )}
      </main>
    </>
  );
}
export function App() {
  const [benchmark, explore] = useState(false);
  const [user, setUser] = useState<User | null>(null);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  useEffect(() => {
    api<User>("me")
      .then(setUser)
      .catch((e) => {
        if (!(e instanceof RequestError && e.status === 401))
          setError(message(e));
      })
      .finally(() => setBusy(false));
  }, []);
  const exit = useCallback((reason: string) => {
    setUser(null);
    setError(reason);
  }, []);
  if (benchmark) return <Benchmark back={() => explore(false)} />;
  if (user) return <Workspace user={user} exit={exit} />;
  return (
    <main className="access">
      <section className="intro">
        <Brand />
        <div>
          <small>Equity research</small>
          <h1>
            Put every forecast
            <br />
            to the test.
          </h1>
          <p>
            Compare models against zero return, explore trading costs and
            inspect the evidence behind each result.
          </p>
        </div>
        <Landscape />
      </section>
      <section className="sign">
        <form
          onSubmit={async (e) => {
            e.preventDefault();
            const body = Object.fromEntries(new FormData(e.currentTarget));
            setBusy(true);
            setError("");
            try {
              setUser(await api<User>("login", body));
            } catch (e) {
              setError(message(e));
            } finally {
              setBusy(false);
            }
          }}
        >
          <small>Research workspace</small>
          <h1>Sign in</h1>
          <label>
            Username
            <input
              name="username"
              maxLength={48}
              autoComplete="username"
              required
            />
          </label>
          <label>
            Password
            <input
              type="password"
              name="password"
              maxLength={256}
              autoComplete="current-password"
              required
            />
          </label>
          {error && <p role="alert">{error}</p>}
          <button disabled={busy}>
            {busy ? "Checking access…" : "Sign in"}
            <ArrowRight size={18} />
          </button>
          <button
            className="outline"
            type="button"
            disabled={busy}
            onClick={() => explore(true)}
          >
            Explore synthetic benchmark
          </button>
          <p>Need access? Ask your workspace administrator for an account.</p>
        </form>
      </section>
    </main>
  );
}

function Workspace({
  user,
  exit,
}: {
  user: User;
  exit: (reason: string) => void;
}) {
  const [id, select] = useState("");
  const [runs, setRuns] = useState<Run[]>();
  const [run, setRun] = useState<Run | Result>();
  const [error, setError] = useState("");
  const [draft, reset] = useState(0);
  const [version, refresh] = useState(0);
  const [show, setShow] = useState(false);
  const fail = useCallback(
    (e: unknown) => {
      if (e instanceof RequestError && e.status === 401)
        exit("Session expired. Sign in again.");
      else setError(message(e));
    },
    [exit],
  );
  useEffect(() => {
    let disposed = false;
    let timer: number;
    async function load() {
      try {
        const [list, current] = await Promise.all([
          api<{ runs: Run[] }>("runs"),
          id ? api<Run | Result>("runs/" + encodeURIComponent(id)) : undefined,
        ]);
        if (disposed) return;
        setRuns(list.runs);
        setRun(current);
        setError("");
        if (
          [...list.runs, ...(current ? [current] : [])].some(
            (r) => r.status === "QUEUED" || r.status === "RUNNING",
          )
        )
          timer = window.setTimeout(load, 3000);
      } catch (e) {
        if (!disposed) fail(e);
      }
    }
    void load();
    return () => {
      disposed = true;
      clearTimeout(timer);
    };
  }, [id, version, fail]);
  function open(next: string) {
    if (!next) reset((n) => n + 1);
    select(next);
    setShow(false);
    setError("");
    refresh((v) => v + 1);
    window.scrollTo(0, 0);
  }
  const current = run?.run_id === id ? run : undefined;
  return (
    <>
      <header>
        <Brand />
        <div className="actions">
          <span>{user.username}</span>
          <button
            className="plain mobile"
            onClick={() => setShow(!show)}
            aria-expanded={show}
          >
            <History size={18} /> History
          </button>
          <button
            className="plain"
            onClick={async () => {
              try {
                await api("logout", {});
                exit("");
              } catch (e) {
                fail(e);
              }
            }}
          >
            <LogOut size={17} /> Sign out
          </button>
        </div>
      </header>
      <div className="workspace">
        <aside className={show ? "open" : ""}>
          <button onClick={() => open("")}>
            <Plus size={18} /> New analysis
          </button>
          <div className="row">
            <small>Recent runs</small>
            <button
              className="plain"
              aria-label="Refresh history"
              onClick={() => refresh((v) => v + 1)}
            >
              <RefreshCw size={16} />
            </button>
          </div>
          {runs?.length === 0 ? (
            <p>Your last 50 analyses will appear here.</p>
          ) : (
            runs?.map((r) => (
              <button
                className="history"
                aria-current={r.run_id === id}
                key={r.run_id}
                onClick={() => open(r.run_id)}
              >
                <b>{title(r)}</b>
                <span>{stamp(r.created_at)}</span>
                <span className={r.status}>{r.status.toLowerCase()}</span>
              </button>
            ))
          )}
        </aside>
        <main className="content">
          {error && (
            <div role="alert">
              {error}
              <button className="plain" onClick={() => refresh((v) => v + 1)}>
                Retry loading
              </button>
            </div>
          )}
          {!id ? (
            <NewRun key={draft} user={user} open={open} expire={exit} />
          ) : !current ? (
            !error && <p role="status">Loading analysis…</p>
          ) : current.status === "COMPLETED" &&
            "structured_report" in current ? (
            <Report key={id} run={current as Result} />
          ) : (
            <>
              <small>{stamp(current.created_at)}</small>
              <h1>{title(current)}</h1>
              <p>{current.request.query}</p>
              {current.status === "FAILED" ? (
                <p role="alert">{failureMessage(current.error)}</p>
              ) : (
                <p role="status">
                  {current.status === "QUEUED"
                    ? "Queued for analysis…"
                    : "Running analysis…"}{" "}
                  You can leave this page and return through history.
                </p>
              )}
              <button onClick={() => open("")}>New analysis</button>
            </>
          )}
        </main>
      </div>
    </>
  );
}
