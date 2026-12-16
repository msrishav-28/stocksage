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
