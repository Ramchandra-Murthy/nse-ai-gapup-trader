"""Walk-forward backtest (QuantInsti ch.4/7: chronological, retrained on a rolling basis; Dolzhenko ch.2:
judge by profit factor / drawdown / recovery factor, not return alone).

Per test day: rank that morning's gap-ups with the SAME ranking code as live, buy at the open, then either
exit at the close, or use the live engine's ATR stop / R-multiple target ("bracket"). Daily bars cannot tell
which of stop/target came first, so if both could have hit we assume the stop (conservative).
Costs + slippage deducted. Caveats: survivorship bias (today's constituents); open-print fills optimistic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .costmodel import passes_cost_gate
from .model import GapModel
from .metrics import performance
from .ranking import rank_candidates


def oos_probabilities(panel: pd.DataFrame, retrain_every: int = 21, min_train_days: int = 252) -> pd.DataFrame:
    """Out-of-sample model probabilities: each block of `retrain_every` days is scored by a model that only
    saw earlier days. Returns the panel rows from the first test block onward, with a `prob` column."""
    dates = np.sort(panel["date"].unique())
    if len(dates) <= min_train_days + 20:
        raise ValueError("Not enough history for a walk-forward backtest")
    parts = []
    for i in range(min_train_days, len(dates), retrain_every):
        train = panel[panel["date"] < dates[i]]
        nxt = dates[i + retrain_every] if i + retrain_every < len(dates) else None
        test = panel[(panel["date"] >= dates[i]) & ((panel["date"] < nxt) if nxt is not None else True)].copy()
        try:
            model = GapModel().fit(train)
        except ValueError:
            continue
        ok = test[model.features].notna().all(axis=1)
        test["prob"] = np.nan
        if ok.any():
            test.loc[ok, "prob"] = model.predict(test.loc[ok])
        parts.append(test)
    if not parts:
        raise ValueError("No model could be trained")
    return pd.concat(parts)


def trade_returns(df: pd.DataFrame, cfg: Config, bracket: bool) -> pd.Series:
    """Per-trade open->exit return net of costs."""
    cost = (cfg.cost_bps_roundtrip + 2 * cfg.slippage_bps) / 1e4
    if not bracket:
        return df["intraday"] - cost
    risk = np.maximum(cfg.stop_atr_mult * df["atr_pct"], 0.004)
    stop_hit = df["low_rel"] <= -risk
    tgt_hit = df["high_rel"] >= cfg.target_r * risk
    ret = np.where(stop_hit, -risk, np.where(tgt_hit, cfg.target_r * risk, df["intraday"]))
    return pd.Series(ret, index=df.index) - cost


def strategy_series(oos: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.Series]:
    """Daily returns for several variants + number of bracket trades per day."""
    rows, ntrades = {}, {}
    for d, day in oos.groupby("date"):
        day = day.dropna(subset=["intraday", "high_rel", "low_rel"])
        ai = rank_candidates(day, cfg, use_prob=True)
        base = rank_candidates(day, cfg, use_prob=False)
        sig = (ai[(ai["prob"] >= cfg.min_prob) & passes_cost_gate(cfg, ai["atr_pct"])]
               .head(cfg.max_positions) if len(ai) else ai)
        rows[d] = {
            "ai_top20_close": trade_returns(ai, cfg, False).mean() if len(ai) else 0.0,
            "ai_signals_close": trade_returns(sig, cfg, False).mean() if len(sig) else 0.0,
            "ai_signals_bracket": trade_returns(sig, cfg, True).mean() if len(sig) else 0.0,
            "gap_only_top20_close": trade_returns(base, cfg, False).mean() if len(base) else 0.0,
            "all_gapups_close": trade_returns(day[day["gap"] > 0.003], cfg, False).mean()
            if (day["gap"] > 0.003).any() else 0.0}
        ntrades[d] = len(sig)
    return pd.DataFrame.from_dict(rows, orient="index").sort_index(), pd.Series(ntrades).sort_index()


def walk_forward(panel: pd.DataFrame, cfg: Config, retrain_every: int = 21,
                 min_train_days: int = 252) -> tuple[pd.DataFrame, dict]:
    oos = oos_probabilities(panel, retrain_every, min_train_days)
    res, n = strategy_series(oos, cfg)
    res["n_bracket_trades"] = n
    return res, {c: performance(res[c]) for c in res.columns if c != "n_bracket_trades"}
