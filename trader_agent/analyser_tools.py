"""Tools that let the agent read YOUR analyser (nse_ai_trader): scans, model quality, track record, snapshots.

Every tool is read-only (analysis only). Nothing here places an order or changes the analyser's files, except
`save_note`, which writes to the agent's own memory file.
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd

from nse_ai_trader.config import IST, Config

from . import memory
from .core import tool
from .core.market_tools import get_gap_stats
from .core.builtin_tools import get_current_time, search_web
from .core.paper_trading import journal_stats, read_journal_rows
from .edge import scanner_edge


def _newest_scan(cfg: Config):
    files = sorted(cfg.scans_dir.glob("scan_*.csv"))
    return files[-1] if files else None


def _age_note(path: Path, data_day: str | None = None) -> str:
    """Age of a data file. `data_day` (YYYY-MM-DD from a scan's file name) is the day the DATA is from; it is
    more trustworthy than the file's write time."""
    mtime = datetime.fromtimestamp(path.stat().st_mtime, IST)
    now = datetime.now(IST)
    day = data_day or f"{mtime:%Y-%m-%d}"
    stale = f" STALE: data is from {day}, not today ({now:%Y-%m-%d})." if day != f"{now:%Y-%m-%d}" else ""
    return f"file {path.name}, data day {day}, written {mtime:%Y-%m-%d %H:%M} IST.{stale}"


def load_model(cfg: Config):
    from nse_ai_trader.model import GapModel
    return GapModel.load(cfg.model_path)


def model_auc(cfg: Config):
    """Hold-out AUC saved by `train`, or None."""
    model = load_model(cfg)
    auc = (getattr(model, "holdout", None) or {}).get("auc") if model is not None else None
    return float(auc) if auc is not None and math.isfinite(float(auc)) else None


def build_tools(cfg: Config) -> List:
    """All analyser tools bound to one Config (so they read the right data folder)."""

    @tool
    def model_quality() -> str:
        """How good is the AI model? Returns the hold-out AUC measured at training time and a plain verdict
        (weak < 0.55, modest < 0.60, decent). ALWAYS check this before trusting any probability."""
        from nse_ai_trader.dashboard import model_quality as mq
        model = load_model(cfg)
        q = mq(model)
        h = (getattr(model, "holdout", None) or {}) if model is not None else {}
        extra = ", ".join(f"{k}={v}" for k, v in h.items())
        return f"level={q['level']}; {q['text']}" + (f" | holdout: {extra}" if extra else "")

    @tool
    def latest_scan(top: int = 10) -> str:
        """The newest saved scan: top-ranked liquid gap-ups with price, gap %, live %, model probability (prob),
        relative volume, ATR % and whether the scanner flagged a TRADE signal. Also says how old the file is."""
        f = _newest_scan(cfg)
        if f is None:
            return "No scan files yet. Run: python -m nse_ai_trader scan (or the dashboard) first."
        df = pd.read_csv(f).head(max(1, int(top)))
        lines = [f"Scan {_age_note(f, f.stem.split('_')[1])}", f"candidates_shown: {len(df)}"]
        for _, r in df.iterrows():
            lines.append(f"#{int(r['rank'])} {r['symbol']} price {r['price']:.2f} gap {r['gap_pct']:.2f}% "
                         f"live {r['live_pct']:.2f}% since_open {r.get('since_open_pct', float('nan')):.2f}% "
                         f"prob {r['prob']:.3f} rvol {r.get('rvol_live', float('nan')):.2f} "
                         f"atr {r.get('atr_pct', float('nan')):.4f} signal {bool(r['signal'])}")
        return "\n".join(lines)

    @tool
    def market_snapshot() -> str:
        """Market breadth from the latest all-stocks table (data/latest_all.csv): how many stocks are up/down,
        how many liquid gap-ups, and the top liquid gainers."""
        f = cfg.data_dir / "latest_all.csv"
        if not f.exists():
            return "No latest_all.csv yet. Run: python -m nse_ai_trader scan --all (or the dashboard)."
        df = pd.read_csv(f)
        liquid = df[df["liquid"].astype(bool)] if "liquid" in df else df
        up, down = int((df["live_pct"] > 0).sum()), int((df["live_pct"] < 0).sum())
        gapups = int(((liquid["gap_pct"] >= 0.5) & (liquid["gap_pct"] <= cfg.max_gap_pct)).sum())
        top = liquid.sort_values("live_pct", ascending=False).head(5)
        lines = [f"Breadth {_age_note(f)}", f"stocks {len(df)}, advancing {up}, declining {down}, "
                 f"liquid {len(liquid)}, liquid gap-ups (>=0.5%) {gapups}"]
        for _, r in top.iterrows():
            lines.append(f"gainer {r['symbol']} live {r['live_pct']:.2f}% gap {r['gap_pct']:.2f}% prob {r['prob']:.3f}")
        return "\n".join(lines)

    @tool
    def watchlist_status() -> str:
        """The persistent watchlist: symbols, why they were added, price when added."""
        from nse_ai_trader.watchlist import Watchlist
        items = Watchlist(cfg.watchlist_path).items
        if not items:
            return "Watchlist is empty."
        return "\n".join(f"{s}: added {v['added'][:16]}, price_added {v.get('price_added')}, {v['reason']}"
                         for s, v in list(items.items())[-20:])

    @tool
    def signal_track_record() -> str:
        """Scores past scanner TRADE signals against what happened (did the stock close above its open?).
        Returns precision and average open-to-close %, plus the analyser's own retrain advice."""
        from nse_ai_trader.monitor import live_signal_stats, should_retrain
        try:
            s = live_signal_stats(cfg, "yfinance")
            r = should_retrain(cfg, "yfinance")
        except Exception as e:
            return f"Track record unavailable: {e}"
        return f"{s} | retrain advice: {r}"

    @tool
    def go_live_readiness() -> str:
        """The analyser's go-live checklist computed from the paper-trading journal (PASS/FAIL per check)."""
        from nse_ai_trader.monitor import readiness
        try:
            checks = readiness(cfg, "yfinance")
        except Exception as e:
            return f"Readiness unavailable: {e}"
        return "\n".join(f"{'PASS' if ok else 'FAIL'} {name}: {val}" for name, ok, val in checks)

    @tool
    def recorded_days() -> str:
        """How many days of intraday snapshots the dashboard has recorded (needed for the edge study)."""
        from nse_ai_trader.recorder import SnapshotRecorder
        s = SnapshotRecorder(cfg).summary()
        if not len(s):
            return "days_recorded: 0. No snapshots recorded yet."
        return f"days_recorded: {len(s)}\n" + s.to_string(index=False)

    @tool
    def scanner_edge_study(entry: str = "09:45", top_n: int = 10, min_gap_pct: float = 0.5) -> str:
        """Test on recorded snapshots whether the model's top-N picks (by probability) beat simply buying ALL
        liquid gap-ups, net of costs. Returns days, average returns, t-stat and a verdict."""
        from nse_ai_trader.snapshot_study import load_snapshots
        snaps = load_snapshots(cfg)
        _, summary = scanner_edge(snaps, cfg, entry=entry, top_n=int(top_n), min_gap_pct=float(min_gap_pct))
        return str(summary)

    @tool
    def recall_notes(last_n: int = 6) -> str:
        """Your own notes from earlier sessions (what you flagged before, lessons). Read at the start."""
        return memory.recent_notes(cfg.data_dir, int(last_n))

    @tool
    def save_note(note: str) -> str:
        """Save one short factual note for future sessions (e.g. 'Flagged X and Y on 2026-12-14; check results')."""
        memory.add_note(cfg.data_dir, note)
        return "saved"

    return [model_quality, latest_scan, market_snapshot, watchlist_status, signal_track_record, go_live_readiness,
            recorded_days, scanner_edge_study, recall_notes, save_note,
            get_gap_stats, search_web, get_current_time,
            journal_stats, read_journal_rows]


# The research agent's complete toolset. Anything that writes or executes is deliberately absent: paper trades are
# journaled only by the human-run CLI (python -m trader_agent paper ...). `save_note` writes only the agent's own
# memory file. tests/test_agent.py fails if a tool is added here without being listed.
ALLOWED_TOOL_NAMES = {
    "model_quality", "latest_scan", "market_snapshot", "watchlist_status", "signal_track_record",
    "go_live_readiness", "recorded_days", "scanner_edge_study", "recall_notes", "save_note",
    "get_gap_stats", "search_web", "get_current_time", "journal_stats", "read_journal_rows"}
