"""Post-test descriptive splits, never used for training or selecting models."""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .data import write_json
from .evaluation import predictive_metrics


def regimes(predictions: pd.DataFrame, features: pd.DataFrame) -> dict:
    keys = ["date", "symbol"]
    table = predictions.merge(
        features[keys + ["volatility_20"]], on=keys, how="left", validate="many_to_one"
    )
    if (
        table.empty
        or not np.isfinite(table.volatility_20).all()
        or table.duplicated(keys + ["model"]).any()
    ):
        raise ValueError("Invalid diagnostic observations")
    # Equal-weight symbol/session observations. Median ties stay in low.
    threshold = table.drop_duplicates(keys).volatility_20.median()
    output: dict = {}
    for label, frame in (
        ("low_vol", table[table.volatility_20 <= threshold]),
        ("high_vol", table[table.volatility_20 > threshold]),
    ):
        output[label] = {}
        for model in table.model.unique():
            group = frame[frame.model == model]
            if group.empty:
                output[label][model] = {
                    "n": 0,
                    "mae": None,
                    "rmse": None,
                    "coverage_80": None,
                    "mae_delta_vs_zero": None,
                }
                continue
            stats = predictive_metrics(group)
            output[label][model] = {k: stats[k] for k in ("n", "mae", "rmse", "coverage_80")}
            output[label][model]["mae_delta_vs_zero"] = stats["mae"] - float(
                group.target.abs().mean()
            )
    return output


def run_diagnostics(run_dir: Path, features: pd.DataFrame, run_id: str | None = None) -> dict:
    destination = run_dir / "diagnostics.json"
    if destination.exists():
        raise FileExistsError("Diagnostics exist")
    predictions = pd.read_csv(
        run_dir / "predictions.csv",
        parse_dates=["date"],
        dtype={"symbol": str},
        keep_default_na=False,
        float_precision="round_trip",
    )
    models = json.loads((run_dir / "metrics.json").read_bytes())["models"]
    baseline = models["zero"]["overall"]["mae"]
    costs = {
        name: {
            cost: {
                "active_fraction": row["active_fraction"],
                "net_compound_return": row["net_compound_return"],
                "beats_zero_mae": model["overall"]["mae"] < baseline,
            }
            for cost, row in model["long_cash"].items()
        }
        for name, model in models.items()
    }
    report = {
        "run_id": run_id or run_dir.name,
        "generated_at": datetime.now(UTC).isoformat(),
        "volatility_regimes": regimes(predictions, features),
        "cost_breakeven": costs,
    }
    write_json(destination, report)
    return {
        "diagnostics_path": str(destination),
        "volatility_regimes": report["volatility_regimes"],
        "cost_breakeven": costs,
    }
