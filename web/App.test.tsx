import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, it, expect, vi } from "vitest";
import { App } from "./App";
import { Series } from "./Series";
import type { Result } from "./api";
const user = {
  username: "demo",
  providers: ["synthetic", "yfinance"],
  filings: true,
  llm: true,
  context: true,
};
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
function setup() {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(Response.json(user))
    .mockResolvedValueOnce(Response.json({ runs: [] }));
  vi.stubGlobal("fetch", fetch);
  render(<App />);
  return fetch;
}
it("keeps the user signed out after rejected credentials", async () => {
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockImplementation(() =>
        Promise.resolve(Response.json({ detail: "Denied" }, { status: 401 })),
      ),
  );
  render(<App />);
  await userEvent.type(screen.getByLabelText("Username"), "demo");
  await userEvent.type(screen.getByLabelText("Password"), "invalid");
  await userEvent.click(screen.getByRole("button", { name: "Sign in" }));
  expect((await screen.findByRole("alert")).textContent).toContain("Denied");
  expect(screen.queryByText("New analysis")).toBeNull();
});
it("handles empty history, sends a protected offline request and displays failure", async () => {
  const fetch = setup().mockResolvedValueOnce(
    Response.json({ detail: "Queue full" }, { status: 429 }),
  );
  await screen.findByText(/last 50 analyses/);
  await userEvent.click(screen.getByText("Run analysis"));
  expect((await screen.findByRole("alert")).textContent).toContain(
    "Queue full",
  );
  const [path, options] = fetch.mock.calls[2];
  expect(path).toBe("/v1/analyze");
  expect(options.headers["X-StockSage"]).toBe("1");
  expect(JSON.parse(options.body)).toMatchObject({
    provider: "synthetic",
    symbols: [],
    filings: false,
    use_llm: false,
  });
});
it("prevents duplicate symbols and never transfers filing consent to calendar alignment", async () => {
  const fetch = setup();
  await userEvent.selectOptions(
    await screen.findByLabelText("Data source"),
    "yfinance",
  );
  await userEvent.type(screen.getByLabelText("Ticker symbols"), "aapl");
  await userEvent.click(screen.getByLabelText(/SEC filings/));
  await userEvent.type(screen.getByLabelText("Ticker symbols"), ", AAPL");
  expect(
    (screen.getByLabelText(/shared trading/) as HTMLInputElement).checked,
  ).toBe(false);
  fireEvent.change(screen.getByLabelText("Start date"), {
    target: { value: "2020-01-01" },
  });
  fireEvent.change(screen.getByLabelText("End date"), {
    target: { value: "2024-01-01" },
  });
  await userEvent.click(screen.getByText("Run analysis"));
  expect((await screen.findByRole("alert")).textContent).toContain("distinct");
  expect(fetch).toHaveBeenCalledTimes(2);
});
it("returns to sign in if a session expires on submission", async () => {
  setup().mockResolvedValueOnce(
    Response.json({ detail: "Expired" }, { status: 401 }),
  );
  await userEvent.click(await screen.findByText("Run analysis"));
  await screen.findByText(/Session expired/);
  expect(screen.queryByText("Run analysis")).toBeNull();
});
it("inspects session values and clears stale readings when the model changes", async () => {
  const run = {
    run_id: "abc",
    forecast: { forecasts: [{ symbol: "SYN0" }] },
    metrics: { models: { ridge: {}, zero: {} } },
  } as unknown as Result;
  vi.stubGlobal(
    "fetch",
    vi
      .fn()
      .mockResolvedValueOnce(
        Response.json({
          truncated: true,
          points: [
            { date: "2020-01-01", actual: 0.09, prediction: 0 },
            { date: "2020-01-02", actual: 0, prediction: -0.01 },
          ],
        }),
      )
      .mockResolvedValueOnce(Response.json({ points: [] })),
  );
  render(<Series run={run} names={{}} />);
  const slider = await screen.findByRole("slider");
  expect(slider.getAttribute("aria-valuetext")).toContain("-1.000%");
  fireEvent.change(slider, { target: { value: "0" } });
  expect(slider.getAttribute("aria-valuetext")).toContain("9.000%");
  await userEvent.selectOptions(
    screen.getByLabelText("Forecast model"),
    "zero",
  );
  await screen.findByText("No sessions available.");
  expect(screen.queryByRole("slider")).toBeNull();
});
it("fills the three-year preset and reuses the same key for an uncertain retry", async () => {
  const fetch = setup()
    .mockRejectedValueOnce(new Error("timeout"))
    .mockResolvedValueOnce(
      Response.json({ detail: "Queue full" }, { status: 429 }),
    );
  await userEvent.click(await screen.findByText(/Compare SPY/));
  expect(screen.queryByText(/Include news/)).toBeNull();
  const button = screen.getByText("Run analysis");
  await userEvent.click(button);
  await screen.findByText(/Check your connection/);
  await userEvent.click(button);
  await screen.findByText("Queue full");
  const first = fetch.mock.calls[2][1];
  expect(first.headers["Idempotency-Key"]).toMatch(/^[a-f0-9-]{36}$/);
  expect(fetch.mock.calls[3][1].headers["Idempotency-Key"]).toBe(
    first.headers["Idempotency-Key"],
  );
  expect(JSON.parse(first.body)).toMatchObject({
    provider: "yfinance",
    symbols: ["SPY", "QQQ", "IWM"],
    end: new Date(Date.now() - 86400000).toISOString().slice(0, 10),
    context: false,
  });
});
it("opens a public benchmark and returns safely when the archive is unavailable", async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(
      Response.json({ detail: "Sign in" }, { status: 401 }),
    )
    .mockResolvedValueOnce(
      Response.json({ detail: "Archive unavailable" }, { status: 503 }),
    );
  vi.stubGlobal("fetch", fetch);
  render(<App />);
  await userEvent.click(await screen.findByText("Explore synthetic benchmark"));
  expect((await screen.findByRole("alert")).textContent).toBe(
    "Archive unavailable",
  );
  expect(fetch.mock.calls[1][0]).toBe("/v1/benchmark");
  await userEvent.click(screen.getByText("Back to sign in"));
  await screen.findByLabelText("Password");
});
it("does not transfer a single-ticker context choice to a multi-ticker request", async () => {
  setup();
  await userEvent.selectOptions(
    await screen.findByLabelText("Data source"),
    "yfinance",
  );
  await userEvent.type(screen.getByLabelText("Ticker symbols"), "MSFT");
  await userEvent.click(screen.getByLabelText(/Include news/));
  await userEvent.type(screen.getByLabelText("Ticker symbols"), ",SPY");
  expect(screen.queryByText(/Include news/)).toBeNull();
  expect(
    (screen.getByLabelText(/shared trading/) as HTMLInputElement).checked,
  ).toBe(false);
});
import { Audit, Context } from "./Audit";
it("shows data quality, unavailable calibration and ticker-specific snapshot ranges", async () => {
  const run = {
    forecast: {
      asof_session_close: "2025-05-01",
      forecasts: [
        { symbol: "X", model: "zero", prediction: 0, q10: -0.05, q90: 0.05 },
        { symbol: "Y", model: "zero", prediction: 0, q10: -0.01, q90: 0.01 },
      ],
    },
    metrics: { models: { zero: { calibration: { n: 0, rolling: [] } } } },
    provenance: {
      input_rows: 4,
      data: {
        source: "Fixture",
        adjustment: "raw",
        retrieved_at: "2025-05-02",
        quality: {
          X: {
            latest_session: "2025-05-01",
            latest_close: 91,
            latest_volume: 0,
            anomaly_flags: ["ZERO_VOLUME"],
          },
        },
      },
    },
  } as unknown as Result;
  render(
    <Audit run={run} names={{ zero: "Zero" }} percent={(v) => v * 100 + "%"} />,
  );
  screen.getByText(/ZERO VOLUME/);
  screen.getByText(/Adaptive estimates unavailable/);
  screen.getByText("-5% to 5%");
  await userEvent.selectOptions(screen.getByLabelText("Ticker"), "Y");
  screen.getByText("-1% to 1%");
});
it("treats external headlines as text and rejects script links", () => {
  const group = {
    status: "no_data",
    source: "Fixture",
    url: "https://example.com/",
    summary: "No eligible data",
    items: [],
  };
  render(
    <Context
      data={{
        symbol: "X",
        asof_utc: "2025-01-01",
        retrieved_at: "2025-02-01",
        news: {
          ...group,
          status: "ok",
          summary: "One headline",
          items: [
            {
              title: "<em>Headline</em>",
              source: "Fixture",
              url: "javascript:alert(1)",
              sentiment: "neutral",
              published_at: "2024-01-01",
            },
          ],
        },
        macro: group,
        fundamentals: group,
      }}
    />,
  );
  expect(screen.getByText("<em>Headline</em>").closest("a")).toBeNull();
  expect(screen.getAllByText("No eligible data")).toHaveLength(2);
});
