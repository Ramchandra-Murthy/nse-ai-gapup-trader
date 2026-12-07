"""Two-stage parameter search (Dolzhenko ch.2): wide ranges + coarse random sampling first, then narrow the
bounds around the best results and sample again; sensible constraints only. Overfitting guard: the search sees
only the first 70% of out-of-sample days; the last 30% is a forward test the search never touched. Trust the
forward-test numbers, not the in-sample ones. Model probabilities are already walk-forward out-of-sample."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import oos_probabilities, strategy_series
from .config import Config
from .metrics import performance

SPACE = {"min_gap_pct": (0.3, 1.5), "stop_atr_mult": (0.5, 2.0), "target_r": (1.0, 3.0),
         "min_prob": (0.50, 0.60), "w_prob": (0.2, 0.7)}


def _cfg(base: Config, p: dict) -> Config:
    q = dict(p)
    wp = q.pop("w_prob")
    q.update(w_prob=wp, w_gap=0.6 * (1 - wp), w_vol=0.4 * (1 - wp))   # weights always sum to 1
    return base.with_params(q)


def _score(oos: pd.DataFrame, base: Config, p: dict, min_active_days: int = 40):
    res, n = strategy_series(oos, _cfg(base, p))
    r = res["ai_signals_bracket"]
    if (n > 0).sum() < min_active_days:
        return -9.0, r
    perf = performance(r)
    return perf.get("sharpe", -9.0), r


def _sample(space: dict, rng: np.random.Generator) -> dict:
    return {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in space.items()}


def optimize(panel: pd.DataFrame, base: Config, n_coarse: int = 40, n_fine: int = 20, seed: int = 7,
             split: float = 0.7, retrain_every: int = 21) -> dict:
    rng = np.random.default_rng(seed)
    oos = oos_probabilities(panel, retrain_every)
    dates = np.sort(oos["date"].unique())
    cut = dates[int(len(dates) * split)]
    ins, fwd = oos[oos["date"] < cut], oos[oos["date"] >= cut]

    trials = []
    for _ in range(n_coarse):                                            # stage 1: wide, coarse
        p = _sample(SPACE, rng)
        trials.append((_score(ins, base, p)[0], p))
    top = [p for _, p in sorted(trials, key=lambda t: -t[0])[:5]]
    narrow = {}
    for k, (lo, hi) in SPACE.items():                                    # stage 2: narrow around the best
        vals = [p[k] for p in top]
        pad = 0.1 * (hi - lo)
        narrow[k] = (max(lo, min(vals) - pad), min(hi, max(vals) + pad))
    for _ in range(n_fine):
        p = _sample(narrow, rng)
        trials.append((_score(ins, base, p)[0], p))
    best_score, best = max(trials, key=lambda t: t[0])

    default = {k: getattr(base, k) for k in SPACE}
    out = {"best_params": best, "split_date": str(pd.Timestamp(cut).date()), "n_trials": len(trials)}
    for name, p in (("default", default), ("best", best)):
        for part, data in (("in_sample", ins), ("forward_test", fwd)):
            out[f"{name}_{part}"] = performance(_score(data, base, p, min_active_days=0)[1])
    return out
