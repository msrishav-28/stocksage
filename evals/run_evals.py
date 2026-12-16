"""Run deterministic evidence checks, optionally followed by metered model probes."""

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))


def main() -> int:
    from test_agent_verifier import AuditCases

    from stocksage.agent import ask
    from stocksage.agent.verifier import read

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true")
    mode.add_argument(
        "--live", action="store_true", help="Adds paid OpenAI calls using generated data only."
    )
    parser.add_argument("--out", type=Path, default=Path("eval_summary.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    cases = json.loads(Path(__file__).with_name("cases.json").read_bytes())
    if len({c["case"] for c in cases}) != len(cases) or len(cases) < 15:
        raise ValueError("Invalid case list")
    rows = []

    class Results(unittest.TextTestResult):
        def __init__(self, stream, descriptions: bool, verbosity: int):
            super().__init__(stream, descriptions, verbosity)

        def startTest(self, test):
            self.start = perf_counter()
            super().startTest(test)

        def stopTest(self, test):
            rows.append(
                {
                    "case": test.id().split(".")[-1],
                    "passed": all(t != test for t, _ in self.failures + self.errors + self.skipped),
                    "elapsed_ms": 1000 * (perf_counter() - self.start),
                    "tokens": 0,
                }
            )
            super().stopTest(test)

    suite = unittest.TestSuite(AuditCases(item["case"]) for item in cases)
    result = unittest.TextTestRunner(resultclass=Results).run(suite)
    if len(rows) != len(cases) or result.skipped:
        return 1
    if args.live and result.wasSuccessful():
        with tempfile.TemporaryDirectory() as tmp:
            for cost in [5, 10, 20]:
                folder = Path(tmp) / str(cost)
                start = perf_counter()
                try:
                    report = ask(
                        f"Compare average errors and net returns at {cost} bps.",
                        folder,
                        cost_bps=cost,
                        use_llm=True,
                    )
                    passed = "Zero won" in report["executive_finding"]
                except ValueError:
                    passed = False
                trace = read(folder, "agent_trace.json")
                rows.append(
                    {
                        "case": f"live_cost_{cost}",
                        "passed": passed,
                        "elapsed_ms": 1000 * (perf_counter() - start),
                        "tokens": trace["total_prompt_tokens"] + trace["total_completion_tokens"],
                    }
                )
    grounding = [
        r
        for r in rows
        if r["case"]
        in (
            "test_fake_number",
            "test_forged_path",
            "test_missing_number",
            "test_custom_cost",
            "test_historical_and_injection",
        )
    ]

    def rate(items):
        return sum(r["passed"] for r in items) / len(items)

    summary = {
        "mode": "live" if args.live else "offline",
        "cases": rows,
        "pass_rate": rate(rows),
        "grounding_accuracy": rate(grounding),
        "total_tokens": sum(r["tokens"] for r in rows),
        "mean_latency_ms": sum(r["elapsed_ms"] for r in rows) / len(rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    return int(rate(rows) != 1)


if __name__ == "__main__":
    raise SystemExit(main())
