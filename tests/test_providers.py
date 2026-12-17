"""Exercise Alpaca's public data contract with offline fixtures."""

import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from stocksage.ingest import SourceError, fetch_snapshot


@patch.dict("os.environ", APCA_API_KEY_ID="fixture-id", APCA_API_SECRET_KEY="fixture-value")
class AlpacaTests(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "dataset"
        self.bars = [
            {"t": s.tz_convert("UTC").isoformat(), "o": 100, "h": 101, "l": 99, "c": 100, "v": 1200}
            for s in pd.bdate_range("2024-02-19", periods=23, tz="America/New_York")
        ]

    def fetch(self):
        return fetch_snapshot(["AAPL"], "2024-02-19", "2024-04-01", self.out, "alpaca")

    def test_pagination_and_latest(self):
        self.bars[-1].update(h=145, c=140, v=0)
        pages = [
            json.dumps(
                {"symbol": "AAPL", "bars": self.bars[:20], "next_page_token": "next"}
            ).encode(),
            json.dumps(
                {"symbol": "AAPL", "bars": self.bars[20:], "next_page_token": None}
            ).encode(),
        ]
        with patch("stocksage.ingest.get_bytes", side_effect=pages) as get:
            result = self.fetch()
        first, second = get.call_args_list
        self.assertEqual(first.args[0], "https://data.alpaca.markets/v2/stocks/AAPL/bars")
        self.assertEqual(set(first.args[1]), {"APCA-API-KEY-ID", "APCA-API-SECRET-KEY"})
        params = first.kwargs["params"]
        self.assertEqual(
            (params["timeframe"], params["feed"], params["adjustment"]), ("1Day", "iex", "raw")
        )
        self.assertTrue(params["start"].endswith("-05:00"))
        self.assertTrue(params["end"].endswith("-04:00"))
        self.assertNotIn("page_token", params)
        self.assertEqual(second.kwargs["params"]["page_token"], "next")
        self.assertEqual(result["rows"], 23)
        text = Path(result["manifest_path"]).read_text()
        self.assertNotIn("fixture", text)
        info = json.loads(text)["quality"]["AAPL"]
        self.assertEqual(info["latest_session"], "2024-03-20")
        self.assertEqual(info["latest_close"], 140)
        self.assertEqual(info["latest_volume"], 0)
        self.assertEqual(
            info["anomaly_flags"], ["ZERO_VOLUME", "LARGE_CLOSE_CHANGE", "STALE_AT_REQUEST_END"]
        )

    def test_reject_missing_keys(self):
        with (
            patch.dict("os.environ", APCA_API_KEY_ID=""),
            patch("stocksage.ingest.get_bytes") as get,
            self.assertRaisesRegex(SourceError, "MISSING_API_KEY"),
        ):
            self.fetch()
        get.assert_not_called()

    def test_bad_responses(self):
        for response, code in [
            ({"symbol": "AAPL", "bars": []}, "PROVIDER_NOT_FOUND"),
            (
                {"symbol": "AAPL", "bars": self.bars, "next_page_token": "repeat"},
                "VALIDATION_FAILED",
            ),
            ({"symbol": "AAPL", "bars": [{"t": "2024-03-15"}]}, "VALIDATION_FAILED"),
            ({"symbol": "OTHER", "bars": self.bars}, "VALIDATION_FAILED"),
        ]:
            with (
                self.subTest(code=code),
                patch("stocksage.ingest.get_bytes", return_value=json.dumps(response).encode()),
                self.assertRaisesRegex(SourceError, code),
            ):
                self.fetch()
            self.assertFalse(self.out.exists())
