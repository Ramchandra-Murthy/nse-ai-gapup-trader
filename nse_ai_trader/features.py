"""Feature engineering.

Everything a feature uses is known at 09:15: previous-day data plus *today's open*.
Today's High/Low/Close/Volume are never used (they only feed the training label), so the
same code builds training rows and live rows without look-ahead.
"""
from __future__ import annotations

from datetime import time as _t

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


# ---------------------------------------------------------------------------------------------- live path
BASE_COLS = ["prev_close", "ret1", "ret5", "ret20", "rsi14", "atr_pct", "vol_ratio", "dist_high",
             "range_pos", "avg_turnover", "avg_vol20"]


def liquid_subset(hist: dict, n: int) -> dict:
    """The n most liquid symbols by 60-day average traded value (n<=0 keeps all). Used for training/backtests
    so the model learns from tradeable stocks and the walk-forward stays fast; scanning still covers everything."""
    if n <= 0 or len(hist) <= n:
        return hist
    liq = {s: float((d["Close"] * d["Volume"]).tail(60).mean()) for s, d in hist.items() if len(d) >= 80}
    keep = sorted(liq, key=liq.get, reverse=True)[:n]
    return {s: hist[s] for s in keep}


def build_base(history: dict, today) -> pd.DataFrame:
    """Per-symbol features that depend only on PRIOR days. Computed once per day; each live cycle then only needs
    today's open/last/volume (vectorised), which is what makes scanning thousands of stocks every 30 s possible."""
    rows = {}
    ts = pd.Timestamp(today)
    for s, df in history.items():
        prior = df[df.index < ts]
        if len(prior) < 80:
            continue
        c = float(prior["Close"].iloc[-1])
        pseudo = pd.DataFrame({"Open": [c], "High": [c], "Low": [c], "Close": [c], "Volume": [0.0]}, index=[ts])
        f = symbol_features(pd.concat([prior, pseudo])).iloc[-1]
        r = {k: float(f[k]) for k in BASE_COLS if k in f.index and k != "avg_vol20"}
        r["avg_vol20"] = float(prior["Volume"].tail(20).mean())
        rows[s] = r
    return pd.DataFrame.from_dict(rows, orient="index", columns=BASE_COLS) if rows else pd.DataFrame(columns=BASE_COLS)


def live_frame(base: pd.DataFrame, cur: pd.DataFrame, now, liq_turnover: float) -> pd.DataFrame:
    """Join prior-day features with today's bars and add gap / live-move / relative-volume / market features."""
    df = base.join(cur, how="inner")
    df = df[(df["prev_close"] > 0) & (df["open"] > 0) & (df["last"] > 0)].copy()
    if df.empty:
        return df
    df["symbol"] = df.index
    df["date"] = pd.Timestamp(now.date())
    df["gap"] = df["open"] / df["prev_close"] - 1
    df["gap_atr"] = df["gap"] / df["atr_pct"]
    df["price"] = df["last"]
    df["gap_pct"] = df["gap"] * 100
    df["live_pct"] = (df["last"] / df["prev_close"] - 1) * 100
    df["since_open_pct"] = (df["last"] / df["open"] - 1) * 100
    mins = (now.hour * 60 + now.minute) - (9 * 60 + 15) + 1
    frac = min(max(mins, 1), 375) / 375
    df["rvol_live"] = df["volume"] / (df["avg_vol20"] * frac).replace(0, np.nan)
    liq = df["avg_turnover"] >= liq_turnover
    ref = np.sort(df.loc[liq, "gap"].dropna().to_numpy())
    if len(ref) < 20:
        ref = np.sort(df["gap"].dropna().to_numpy())
    df["mkt_gap"] = float(np.median(ref)) if len(ref) else 0.0
    df["gap_rank"] = np.searchsorted(ref, df["gap"].to_numpy()) / max(len(ref), 1)
    df["gap_vs_mkt"] = df["gap"] - df["mkt_gap"]
    return df.replace([np.inf, -np.inf], np.nan)
