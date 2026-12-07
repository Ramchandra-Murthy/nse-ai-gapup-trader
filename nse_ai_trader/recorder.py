"""Snapshot recorder: while the dashboard runs it saves every price it fetches (with a timestamp) to
data/snapshots/snap_<date>.csv.gz. Yahoo only keeps ~7 days of minute data, so this builds YOUR OWN intraday history,
which `study` then uses to test ideas such as "wait until 09:30 and only buy gap-ups that are holding above the open".
About 5-10 MB per trading day (compressed)."""
from __future__ import annotations

import gzip
from datetime import datetime

import pandas as pd

from .config import Config

COLS = ["open", "high", "low", "last", "volume", "prev_close", "prob"]


class SnapshotRecorder:
    def __init__(self, cfg: Config):
        self.dir = cfg.data_dir / "snapshots"

    def path(self, day) -> "Path":
        return self.dir / f"snap_{day}.csv.gz"

    def write(self, now: datetime, rows: pd.DataFrame) -> int:
        if rows is None or rows.empty:
            return 0
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.path(now.date())
        new = not p.exists()
        out = rows.reindex(columns=COLS).round(4)
        out.insert(0, "symbol", rows.index)
        out.insert(0, "time", now.strftime("%Y-%m-%d %H:%M:%S%z"))
        with gzip.open(p, "at", newline="") as f:      # appended gzip members read back as one file
            out.to_csv(f, header=new, index=False)
        return len(out)

    def summary(self) -> pd.DataFrame:
        rows = []
        for f in sorted(self.dir.glob("snap_*.csv.gz")):
            df = pd.read_csv(f, usecols=["time", "symbol"])
            rows.append({"day": f.stem[5:], "rows": len(df), "symbols": df["symbol"].nunique(),
                         "first": str(df["time"].iloc[0])[11:19], "last": str(df["time"].iloc[-1])[11:19]})
        return pd.DataFrame(rows)
