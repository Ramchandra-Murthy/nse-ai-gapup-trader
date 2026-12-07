"""One ranking function shared by the live scanner and the backtest, so they can't drift apart."""
from __future__ import annotations

import pandas as pd

from .config import Config


def rank_candidates(df: pd.DataFrame, cfg: Config, use_prob: bool = True,
                    top_n: int | None = None) -> pd.DataFrame:
    d = df[(df["gap"] * 100 >= cfg.min_gap_pct) & (df["gap"] * 100 <= cfg.max_gap_pct)
           & (df["open"] >= cfg.min_price)
           & (df["avg_turnover"] >= cfg.min_avg_turnover_cr * 1e7)].copy()
    if d.empty:
        return d
    r_gap = d["gap"].rank(pct=True)
    r_vol = d["vol_ratio"].fillna(1.0).rank(pct=True)
    if use_prob and "prob" in d and d["prob"].notna().any():
        d["score"] = cfg.w_prob * d["prob"].rank(pct=True) + cfg.w_gap * r_gap + cfg.w_vol * r_vol
    else:
        d["score"] = 0.65 * r_gap + 0.35 * r_vol
    return d.sort_values("score", ascending=False).head(top_n or cfg.top_n)
