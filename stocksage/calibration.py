"""Prequential diagnostics on frozen test predictions. Never feed results into model fitting."""

import math
from collections import deque
from itertools import combinations

import numpy as np
import pandas as pd

WARMUP = 30
WINDOW = 126
ROLLING = 63
ALPHA = 0.2
STEP = 0.01


def interval_score(y, low, high):
    """Central 80% interval score, in return units. Smaller is better."""
    if np.any(high < low):
        raise ValueError("Reversed prediction interval")
    return high - low + (2 / ALPHA) * (np.maximum(low - y, 0) + np.maximum(y - high, 0))


def adaptive_intervals(group: pd.DataFrame) -> pd.DataFrame:
    """Clipped adaptive conformal inference with per-symbol rolling absolute errors.

    Close-of-session predictions may use labels matured by that close. Before
    warmup the original bounds remain visible but are excluded from ACI scores.
    Clipping/serial dependence preclude a finite-sample coverage guarantee.
    """
    result = group.copy()
    if group.duplicated(["date", "symbol", "model"]).any():
        raise ValueError("Duplicate forecast")
    bounds = group[["q10", "q90"]].to_numpy(dtype=float, copy=True)
    raw = bounds.copy()
    split = bounds.copy()
    cqr = bounds.copy()
    sizes = np.zeros(len(group), dtype=int)
    levels = np.full(len(group), ALPHA)
    for indices in group.groupby(["model", "symbol"], sort=False).indices.values():
        part = group.iloc[indices]
        dates = part.date.to_numpy()
        ends = part.label_end.to_numpy()
        if not part.date.is_monotonic_increasing or np.any(ends <= dates):
            raise ValueError("Invalid forecast chronology")
        points = part.prediction.to_numpy()
        targets = part.target.to_numpy()
        order = ends.argsort(kind="stable")
        cursor = 0
        errors: deque[float] = deque(maxlen=WINDOW)
        scores: deque[float] = deque(maxlen=WINDOW)
        frozen_radius = 0.0
        alpha = ALPHA
        for i, row in enumerate(indices):
            while cursor < len(order) and ends[order[cursor]] <= dates[i]:
                j = order[cursor]
                prev = indices[j]
                y = targets[j]
                if not np.isfinite(y):
                    raise ValueError("Nonfinite mature target")
                if sizes[prev] >= WARMUP:
                    missed = int(not bounds[prev, 0] <= y <= bounds[prev, 1])
                    alpha = min(0.5, max(0.05, alpha + STEP * (ALPHA - missed)))
                errors.append(abs(y - points[j]))
                scores.append(max(raw[prev, 0] - y, y - raw[prev, 1]))
                # Freeze the first calibration split. The underlying point model
                # still refits across folds, so this is an empirical comparator.
                if cursor + 1 == WARMUP:
                    frozen_radius = sorted(errors)[math.ceil((WARMUP + 1) * (1 - ALPHA)) - 1]
                cursor += 1
            n = sizes[row] = len(errors)
            levels[row] = alpha
            if n >= WARMUP:
                rank = math.ceil((n + 1) * (1 - alpha))
                radius = sorted(errors)[rank - 1]
                bounds[row] = [points[i] - radius, points[i] + radius]
                split[row] = [points[i] - frozen_radius, points[i] + frozen_radius]
                correction = sorted(scores)[math.ceil((n + 1) * (1 - ALPHA)) - 1]
                low, high = raw[row]
                # A negative correction can shrink the interval to the empty set.
                # Collapse crossed endpoints to a singleton for scoring.
                if low - correction > high + correction:
                    cqr[row] = (low + high) / 2
                else:
                    cqr[row] = [low - correction, high + correction]
    result[["split_low", "split_high"]] = split
    result[["cqr_low", "cqr_high"]] = cqr
    result[["aci_low", "aci_high"]] = bounds
    result["aci_n"] = sizes
    result["aci_alpha"] = levels
    return result


def _comparison(y, lo, hi):
    return {
        "n": len(y),
        "coverage_80": float(((lo <= y) & (y <= hi)).mean()) if len(y) else None,
        "mean_interval_width": float((hi - lo).mean()) if len(y) else None,
        "interval_score_80": float(interval_score(y, lo, hi).mean()) if len(y) else None,
    }


def calibration_summary(group: pd.DataFrame) -> dict:
    eligible = group[group.aci_n >= WARMUP]
    y, lo, hi = (eligible[col].to_numpy() for col in ("target", "aci_low", "aci_high"))
    scores = pd.DataFrame(
        {
            "date": eligible.date,
            "coverage_80": ((lo <= y) & (y <= hi)).astype(float),
            "mean_interval_width": hi - lo,
            "interval_score_80": interval_score(y, lo, hi),
        }
    )
    summary = {
        key: float(scores[key].mean()) if len(scores) else None for key in scores.columns[1:]
    }
    moving = scores.groupby("date").mean().rolling(ROLLING).mean().dropna().tail(252)
    return {
        **summary,
        "comparators": {
            label: _comparison(y, eligible[a].to_numpy(), eligible[b].to_numpy())
            for label, a, b in [
                ("raw", "q10", "q90"),
                ("static_split", "split_low", "split_high"),
                ("rolling_cqr", "cqr_low", "cqr_high"),
            ]
        },
        "n": len(scores),
        "warmup": WARMUP,
        "window": WINDOW,
        "step": STEP,
        "rolling_sessions": ROLLING,
        "rolling": [{"date": str(date.date()), **row.to_dict()} for date, row in moving.iterrows()],
        "interpretation": "Empirical adaptive coverage on mature observations only. No coverage guarantee.",
    }


def selection_risk(predictions: pd.DataFrame) -> dict:
    """CSCV on fixed out-of-sample session losses; no refitting or tuning.

    Choose the best average MAE on each combination of four chronological
    blocks. Measure how often its complementary rank is below the median.
    Equal in-sample winners share weight. Out-of-sample ties use midranks.
    """
    daily = (
        predictions.assign(error=(predictions.target - predictions.prediction).abs())
        .groupby(["date", "model"])
        .error.mean()
        .unstack()
    )
    n, m = daily.shape
    if n < 160 or m < 4 or daily.isna().any().any():
        return {
            "probability": None,
            "reason": "Requires 160 complete test sessions and four fixed alternatives.",
        }
    values = daily.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Invalid selection losses")
    blocks = np.array_split(values, 8)
    risks = []
    for subset in combinations(range(8), 4):
        train = np.concatenate([blocks[i] for i in subset]).mean(axis=0)
        test = np.concatenate([blocks[i] for i in range(8) if i not in subset]).mean(axis=0)
        if np.ptp(test) == 0 or np.ptp(train) == 0:
            continue
        ranks = pd.Series(test).rank(method="average")
        risks.append(float((ranks[train == train.min()] > (m + 1) / 2).mean()))
    return {
        "probability": float(np.mean(risks)) if risks else None,
        "splits": len(risks),
        "reason": "Descriptive CSCV for MAE selection among fixed forecasts only. Overlapping splits are dependent."
        if risks
        else "No discriminating splits.",
    }
