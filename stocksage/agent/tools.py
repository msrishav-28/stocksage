"""Single-use tools. Agent inputs never include filesystem paths or provider credentials."""

from collections.abc import Callable
from pathlib import Path

from stocksage.data import load_dataset, save_dataset, synthetic
from stocksage.evaluation import Config

from .schemas import Plan
from .verifier import read


def execute(fn: Callable[[], dict]) -> dict:
    try:
        return {"ok": True, "data": fn(), "error_code": None, "error_message": None}
    except Exception as exc:  # noqa: BLE001 - uniform tool failure envelope
        code = getattr(exc, "code", "VALIDATION_FAILED")
        if isinstance(exc, FileNotFoundError):
            code = "FILE_NOT_FOUND"
        if "SHA256" in str(exc) or str(exc) == "HASH_MISMATCH":
            code = "HASH_MISMATCH"
        if "labelled feature sessions" in str(exc):
            code = "INSUFFICIENT_HISTORY"
        return {
            "ok": False,
            "data": None,
            "error_code": code,
            "error_message": "Research stopped at this tool.",
        }


def fetch(
    plan: Plan, out: Path, provider: str, align: bool, csv: Path | None, manifest: Path | None
) -> dict:
    if provider != "synthetic":
        from stocksage.ingest import fetch_snapshot

        return fetch_snapshot(
            plan.symbols,
            plan.start,
            plan.end,
            out,
            provider,
            align,
            csv_path=csv,
            manifest_path=manifest,
        )
    path, meta = save_dataset(
        synthetic(300, 1),
        out,
        {
            "kind": "synthetic",
            "source": "StockSage seed 28",
            "license": "Generated fixture",
            "limitations": "Synthetic integrity check only",
            "adjustment": "raw",
            "point_in_time": False,
        },
    )
    return {
        "csv_path": str(path),
        "manifest_path": str(meta),
        "sha256": read(out, "manifest.json")["sha256"],
        "rows": 300,
        "dropped_dates_count": 0,
    }


def validate_panel(out: Path) -> dict:
    bars, meta = load_dataset(out / "prices.csv", out / "manifest.json")
    return {
        "rows": len(bars),
        "symbols": sorted(bars.symbol.unique()),
        "sha256": meta["sha256"],
        "date_min": str(bars.date.min().date()),
        "date_max": str(bars.date.max().date()),
    }


def run_evaluation(out: Path, cost: float, cross_sectional: bool = False) -> dict:
    from stocksage.__main__ import run

    root = out / "results"
    run(
        out / "data/prices.csv",
        out / "data/manifest.json",
        root,
        Config(
            cost_grid=tuple(dict.fromkeys([0, 5, 10, 25, cost])), cross_sectional=cross_sectional
        ),
    )
    for file in root.iterdir():
        file.rename(out / file.name)
    root.rmdir()
    models = read(out, "metrics.json")["models"]
    return {
        "run_dir": str(out),
        "metrics_path": str(out / "metrics.json"),
        "folds_path": str(out / "folds.json"),
        "forecast_path": str(out / "forecast.json"),
        "zero_mae": models["zero"]["overall"]["mae"],
        "best_model_by_mae": min(models, key=lambda k: models[k]["overall"]["mae"]),
    }


def diagnostics(out: Path) -> dict:
    info = read(out, "diagnostics.json")
    return {
        "diagnostics_path": str(out / "diagnostics.json"),
        "volatility_regimes": info["volatility_regimes"],
        "cost_breakeven": info["cost_breakeven"],
    }


def filings(out: Path, symbol: str, asof: str) -> dict:
    from stocksage.edgar import fetch_edgar_filings

    folder = out / "filings"
    snap = fetch_edgar_filings(symbol, asof, folder)
    (folder / "edgar_snapshot.json").rename(out / "edgar_snapshot.json")
    return {
        "snapshot_path": str(out / "edgar_snapshot.json"),
        "status": snap["status"],
        "filing_count": len(snap["filings"]),
        "accession_numbers": [f["accession_number"] for f in snap["filings"]],
    }
