"""Check prequential calibration against independent arithmetic and perturbations."""

import unittest

import numpy as np
import pandas as pd

from stocksage.calibration import (
    adaptive_intervals,
    calibration_summary,
    interval_score,
    selection_risk,
)
from stocksage.data import synthetic, validate
from stocksage.evaluation import Config, evaluate, forecast_latest
from stocksage.features import build_features
from stocksage.models import CHALLENGER, predict


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2020-01-01", periods=201)
        self.frame = pd.DataFrame(
            {
                "date": dates[:-1],
                "label_end": dates[1:],
                "symbol": "A",
                "model": "zero",
                "target": np.arange(200.0),
                "prediction": 0.0,
                "q10": -1.0,
                "q90": 1.0,
            }
        )

    def test_delay_and_coverage(self):
        result = adaptive_intervals(self.frame)
        self.assertEqual(result.aci_high.iloc[30], 24)
        self.assertEqual(result.split_high.iloc[-1], 24)
        self.assertEqual(result.cqr_high.iloc[30], 24)
        self.assertEqual(result.cqr_high.iloc[-1], 174)
        for row in calibration_summary(result)["comparators"].values():
            self.assertEqual(row["n"], 170)
        self.assertAlmostEqual(result.aci_alpha.iloc[31], 0.192)
        self.assertEqual(result.aci_n.iloc[-1], 126)
        summary = calibration_summary(result)
        self.assertEqual(summary["n"], 170)
        self.assertEqual(len(summary["rolling"]), 108)
        self.assertEqual(summary["coverage_80"], 0)
        self.assertIsNone(calibration_summary(result.iloc[:25])["coverage_80"])
        delayed = self.frame.copy()
        delayed.loc[5, "label_end"] = delayed.date.iloc[70]
        delayed.loc[5, "target"] = 999
        delayed.loc[50:, "target"] = 987
        modified = adaptive_intervals(delayed)
        self.assertEqual(modified.aci_n.iloc[30], 29)
        baseline = adaptive_intervals(delayed.assign(target=self.frame.target))
        pd.testing.assert_series_equal(baseline.aci_high.iloc[:51], modified.aci_high.iloc[:51])

    def test_interval_score(self):
        self.assertEqual(interval_score(3, 0, 2), 12)
        self.assertEqual(interval_score(-2, 0, 2), 22)
        self.assertEqual(interval_score(1, 0, 2), 2)
        with self.assertRaises(ValueError):
            interval_score(0, 2, 1)

    def test_selection(self):
        self.assertIsNone(selection_risk(self.frame)["probability"])
        panel = pd.concat(
            [self.frame.assign(target=0, prediction=i, model=str(i)) for i in range(4)]
        )
        result = selection_risk(panel)
        self.assertEqual(result["probability"], 0)
        self.assertEqual(result["splits"], 70)
        self.assertIsNone(selection_risk(panel.assign(prediction=0))["probability"])

    def test_challenger_and_latest(self):
        features = build_features(validate(synthetic(340, 2)))
        cfg = Config(cross_sectional=True, bootstrap_samples=100, test_size=120)
        p, metrics, _ = evaluate(features, cfg)
        self.assertIn(CHALLENGER, metrics["models"])
        self.assertTrue(p.q50.between(p.q10, p.q90).all())
        for name, group in p.groupby("model"):
            self.assertAlmostEqual(
                metrics["models"][name]["overall"]["pinball_q50"],
                0.5 * (group.q50 - group.target).abs().mean(),
            )
        self.assertEqual(
            len(metrics["models"]["hist_gradient_boosting"]["seed_stability"]["mae"]), 3
        )
        forecasts = forecast_latest(features, cfg, p)["forecasts"]
        self.assertEqual(len(forecasts), 10)
        self.assertTrue(all(row["aci_n"] == 61 for row in forecasts))
        one = features[features.symbol == "SYN0"]
        with self.assertRaisesRegex(ValueError, "two symbols"):
            predict(one.iloc[:60], one.tail(1), CHALLENGER)
