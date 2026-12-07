"""Study ideas on YOUR recorded intraday snapshots (see recorder.py).

For each recorded day we "enter" at the first price seen at/after `entry` (within 10 min, since quiet stocks refresh
every few minutes) and "exit" at the last price seen at/before `exit_` (within 20 min), net of costs from Config.
Variants (gap-ups = opened at least min_gap_pct above the previous close, and liquid: price >= min_price and
Rs 1 crore traded by entry time):
  gapup_all            buy every gap-up at the entry time                       (late-entry baseline)
  holding_above_open   buy only gap-ups still at/above their open at entry time
  holding_top_n        ...and only the N biggest % gainers among them
  holding_ai           ...and model probability >= min_prob
  failing_short        SHORT gap-ups that have fallen below their open by entry time (intraday short)
Nothing here is advice: with fewer than ~20 recorded days any result is anecdotal (look at the t-stat).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import IST, Config
from .costmodel import round_trip_cost_frac
from .metrics import performance
from .recorder import SnapshotRecorder


def load_snapshots(cfg: Config) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(SnapshotRecorder(cfg).dir.glob("snap_*.csv.gz"))]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(df["time"], utc=True).dt.tz_convert(IST)
    df["date"] = t.dt.date
    df["minute"] = t.dt.hour * 60 + t.dt.minute
    return df


def _mins(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def study(df: pd.DataFrame, cfg: Config, entry: str = "09:30", exit_: str = "15:15",
          min_gap_pct: float = 0.5, top_n: int = 10) -> tuple[pd.DataFrame, dict]:
    cost = round_trip_cost_frac(cfg)
    e0, x1 = _mins(entry), _mins(exit_)
    daily: dict[str, dict] = {k: {} for k in
                              ("gapup_all", "holding_above_open", "holding_top_n", "holding_ai", "failing_short")}
    ntr: dict[str, dict] = {k: {} for k in daily}
    for day, d in df.groupby("date"):
        ent = d[(d["minute"] >= e0) & (d["minute"] <= e0 + 10)].sort_values("minute").groupby("symbol").first()
        ex = d[(d["minute"] <= x1) & (d["minute"] >= x1 - 20)].sort_values("minute").groupby("symbol").last()
        j = ent.join(ex[["last"]], rsuffix="_exit", how="inner").dropna(subset=["open", "prev_close", "last", "last_exit"])
        j = j[(j["last"] >= cfg.min_price) & (j["last"] * j["volume"] >= 1e7)]
        j["gap"] = (j["open"] / j["prev_close"] - 1) * 100
        j["live"] = (j["last"] / j["prev_close"] - 1) * 100
        j["ret"] = j["last_exit"] / j["last"] - 1
        g = j[j["gap"] >= min_gap_pct]
        hold = g[g["last"] >= g["open"]]
        sets = {"gapup_all": (g, 1), "holding_above_open": (hold, 1),
                "holding_top_n": (hold.sort_values("live", ascending=False).head(top_n), 1),
                "holding_ai": (hold[hold["prob"] >= cfg.min_prob], 1),
                "failing_short": (g[g["last"] < g["open"]], -1)}
        for k, (s, side) in sets.items():
            ntr[k][day] = len(s)
            daily[k][day] = float((side * s["ret"] - cost).mean()) if len(s) else 0.0
    res = pd.DataFrame(daily).sort_index()
    trades = pd.DataFrame(ntr).sort_index()
    rows = {}
    for k in res.columns:
        p = performance(res[k])
        p["trades"] = int(trades[k].sum())
        rows[k] = p
    return res, rows
