"""Feature engineering.

Everything a feature uses is known at 09:15: previous-day data plus *today's open*.
Today's High/Low/Close/Volume are never used (they only feed the training label), so the
same code builds training rows and live rows without look-ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["gap", "gap_atr", "ret1", "ret5", "ret20", "rsi14", "atr_pct", "vol_ratio",
            "dist_high", "range_pos", "gap_rank", "mkt_gap", "gap_vs_mkt"]


def symbol_features(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    pc = c.shift(1)
    f = pd.DataFrame(index=df.index)
    f["open"] = o
    f["prev_close"] = pc
    f["gap"] = o / pc - 1
    f["ret1"] = pc / c.shift(2) - 1
    f["ret5"] = pc / c.shift(6) - 1
    f["ret20"] = pc / c.shift(21) - 1

    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi14"] = (100 - 100 / (1 + up / dn.replace(0, np.nan))).shift(1)

    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    f["atr_pct"] = (tr.rolling(14).mean() / c).shift(1)          # ATR as a fraction of price
    f["gap_atr"] = f["gap"] / f["atr_pct"]
    f["vol_ratio"] = (v / v.rolling(20).mean()).shift(1)          # yesterday's volume vs 20d avg
    f["dist_high"] = (c / h.rolling(252, min_periods=60).max()).shift(1) - 1
    f["range_pos"] = ((c - l) / (h - l).replace(0, np.nan)).shift(1)  # where yesterday closed in its range
    f["avg_turnover"] = (c * v).rolling(20).mean().shift(1)       # Rs, for the liquidity filter
    return f.replace([np.inf, -np.inf], np.nan)


def add_cross_sectional(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-date features: how big is this gap versus the rest of the market that morning."""
    g = panel.groupby("date")["gap"]
    panel["mkt_gap"] = g.transform("median")
    panel["gap_rank"] = g.rank(pct=True)
    panel["gap_vs_mkt"] = panel["gap"] - panel["mkt_gap"]
    return panel


def build_panel(daily: dict[str, pd.DataFrame], min_rows: int = 80) -> pd.DataFrame:
    """Long table (symbol x date) with features and the label column `intraday` = Close/Open - 1."""
    frames = []
    for sym, df in daily.items():
        if len(df) < min_rows:
            continue
        f = symbol_features(df)
        f["symbol"] = sym
        f["intraday"] = df["Close"] / df["Open"] - 1          # label: open -> close return
        f["high_rel"] = df["High"] / df["Open"] - 1            # used only by the bracket (stop/target) backtest
        f["low_rel"] = df["Low"] / df["Open"] - 1
        f["date"] = f.index
        frames.append(f.reset_index(drop=True))
    if not frames:
        return pd.DataFrame()
    return add_cross_sectional(pd.concat(frames, ignore_index=True))
