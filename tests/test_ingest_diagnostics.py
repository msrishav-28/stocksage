"""Source failures, explicit calendar alignment, and independent diagnostic arithmetic."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

import httpx
import pandas as pd

from stocksage.data import load_dataset, save_dataset, synthetic
from stocksage.diagnostics import regimes
from stocksage.evaluation import Config, walk_forward
from stocksage.features import build_features
from stocksage.ingest import SourceError, fetch_snapshot
from stocksage.runtime import provenance


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "dataset"
        self.frame = synthetic(300, 1).assign(symbol="AAPL")

    def fetch(self, symbols=None, align=False, provider="tiingo", **kwargs):
        return fetch_snapshot(
            symbols or ["AAPL"], "2015-01-01", "2016-12-31", self.out, provider, align, **kwargs
        )

    def test_roundtrip_and_custom_costs(self):
        with patch("stocksage.ingest._download", return_value=self.frame):
            result = self.fetch()
            with self.assertRaisesRegex(SourceError, "EXISTS"):
                self.fetch()
        frame, manifest = load_dataset(Path(result["csv_path"]), Path(result["manifest_path"]))
        self.assertEqual(result["sha256"], manifest["sha256"])
        self.assertEqual(len(frame), 300)
        self.assertEqual(Config(cost_grid=(0, 20.0)).cost_grid, (0, 20))
        for grid in [(), (20, 20), (True,), (-1,), (101,), (float("nan"),)]:
            with self.assertRaises(ValueError):
                Config(cost_grid=grid)
        self.assertEqual(len(next(walk_forward(build_features(frame.iloc[:280]), Config()))[2]), 1)
        with self.assertRaisesRegex(ValueError, "280"):
            next(walk_forward(build_features(frame.iloc[:279]), Config()))
        copy = fetch_snapshot(
            ["AAPL"],
            "2015-01-01",
            "2016-01-01",
            self.root / "copy",
            "local_csv",
            csv_path=Path(result["csv_path"]),
            manifest_path=Path(result["manifest_path"]),
        )
        self.assertLess(copy["rows"], 300)
        self.assertEqual(
            json.loads(Path(copy["manifest_path"]).read_bytes())["upstream_sha256"],
            result["sha256"],
        )

    def test_explicit_alignment(self):
        panels = [self.frame.iloc[1:], self.frame.iloc[:-1].assign(symbol="TCS.NS")]
        with patch("stocksage.ingest._download", side_effect=panels * 2):
            with self.assertRaisesRegex(SourceError, "CALENDAR_MISMATCH"):
                self.fetch(["AAPL", "TCS.NS"])
            result = self.fetch(["AAPL", "TCS.NS"], True)
        self.assertEqual(
            json.loads(Path(result["manifest_path"]).read_bytes())["dropped_dates_count"], 2
        )
        self.assertEqual(result["rows"], 596)

    def test_yahoo_mapping(self):
        bars = self.frame.drop(columns="symbol").set_index("date").rename(columns=str.title)
        bars.index = pd.to_datetime(bars.index)
        bars["Adj Close"] = 1
        with patch("yfinance.Ticker") as ticker:
            history = ticker.return_value.history
            history.return_value = bars
            result = self.fetch(provider="yfinance")
        self.assertIs(history.call_args.kwargs["auto_adjust"], False)
        self.assertEqual(history.call_args.kwargs["end"], "2017-01-01")
        panel, info = load_dataset(Path(result["csv_path"]), Path(result["manifest_path"]))
        self.assertEqual(info["adjustment"], "split_adjusted")
        self.assertAlmostEqual(panel.close.iloc[0], self.frame.close.iloc[0])

    @patch.dict("os.environ", TIINGO_API_KEY="fixture", POLYGON_API_KEY="fixture")
    def test_keyed_providers(self):
        raw = self.frame.drop(columns="symbol")
        tiingo = raw.to_json(orient="records")
        polygon = raw.rename(
            columns={"date": "t", "open": "o", "close": "c", "low": "l", "high": "h", "volume": "v"}
        )
        polygon["t"] = [
            int(pd.Timestamp(s, tz="America/New_York").timestamp() * 1000) for s in polygon.t
        ]
        for provider, data in [
            ("tiingo", tiingo),
            ("polygon", json.dumps({"status": "OK", "results": polygon.to_dict("records")})),
        ]:
            self.out = self.root / provider
            with patch("stocksage.ingest.get_bytes", return_value=data.encode()):
                result = self.fetch(provider=provider)
            panel, info = load_dataset(Path(result["csv_path"]), Path(result["manifest_path"]))
            self.assertEqual(info["adjustment"], "raw")
            self.assertEqual(list(panel.date.dt.strftime("%Y-%m-%d")), list(raw.date))
            self.assertNotIn("fixture", json.dumps(info))
            self.assertAlmostEqual(panel.close.iloc[0], self.frame.close.iloc[0])

    @patch.dict("os.environ", TIINGO_API_KEY="fixture")
    def test_rate_limits_and_errors(self):
        for status, code in [
            (429, "PROVIDER_RATE_LIMITED"),
            (404, "PROVIDER_NOT_FOUND"),
            (200, "PROVIDER_NOT_FOUND"),
            (500, "NETWORK_ERROR"),
        ]:

            def stub(method, url, *, _status=status, **kwargs):
                return httpx.Client(
                    transport=httpx.MockTransport(lambda _: httpx.Response(_status, json=[]))
                ).stream(method, url)

            with (
                patch("stocksage.ingest.httpx.stream", side_effect=stub),
                patch("stocksage.ingest.time.sleep") as sleep,
            ):
                with self.assertRaisesRegex(SourceError, code):
                    self.fetch()
                self.assertEqual(sleep.call_args_list, [call(2), call(4)] if status == 429 else [])
        with (
            patch("stocksage.ingest.httpx.stream", side_effect=httpx.TimeoutException("timeout")),
            self.assertRaisesRegex(SourceError, "NETWORK_ERROR"),
        ):
            self.fetch()
        self.assertFalse(self.out.exists())

    def test_partial_write_and_bad_metadata_rolled_back(self):
        with (
            patch("stocksage.data.write_json", side_effect=OSError("disk full")),
            self.assertRaises(OSError),
        ):
            save_dataset(self.frame, self.out, {})
        with self.assertRaises(ValueError):
            save_dataset(self.frame, self.out, {})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_recursive_hash(self):
        mod = self.root / "stocksage" / "agent" / "dummy.py"
        mod.parent.mkdir(parents=True)
        mod.write_text("one")
        first = provenance(self.root)
        self.assertIn("stocksage/agent/dummy.py", first["source_files"])
        mod.write_text("two")
        self.assertNotEqual(first["source_sha256"], provenance(self.root)["source_sha256"])

    def test_hand_calculated_regimes(self):
        frame = pd.DataFrame(
            {
                "date": range(4),
                "symbol": "A",
                "model": "ridge",
                "target": [1, 2, 3, 4],
                "prediction": [1, 1, 1, 1],
                "q10": 0,
                "q90": 1,
            }
        )
        features = frame[["date", "symbol"]].assign(volatility_20=[1, 2, 3, 4])
        table = regimes(frame, features)
        for label, mae, coverage in [("low_vol", 0.5, 0.5), ("high_vol", 2.5, 0)]:
            row = table[label]["ridge"]
            self.assertEqual(
                (row["n"], row["mae"], row["coverage_80"], row["mae_delta_vs_zero"]),
                (2, mae, coverage, -1),
            )
        self.assertIsNone(
            regimes(frame, features.assign(volatility_20=0))["high_vol"]["ridge"]["mae"]
        )
