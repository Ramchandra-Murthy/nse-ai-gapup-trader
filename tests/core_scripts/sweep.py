"""Offline tests for chronological ORB parameter sweep."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import tempfile
from pathlib import Path
from trader_agent.core import paper_trading as pt
from trader_agent.core.paper_trading import Config, simulate_day, sweep_parameters


def make_candles(day):
    times = []
    h, m = 9, 15
    for _ in range(75):
        times.append(f"{h:02d}:{m:02d}")
        m += 5
        if m >= 60:
            h, m = h + 1, m - 60
    candles = []
    for i, tm in enumerate(times):
        if i < 6:
            o, hi, lo, c = 100.0, 100.5, 99.5, 100.0
        elif i == 6:
            o, hi, lo, c = 100.0, 101.2, 99.9, 101.0
        elif i == 7:
            o, hi, lo, c = 101.0, 101.2, 100.8, 100.9
        else:
            o, hi, lo, c = 100.9, 101.0, 100.7, 100.9
        candles.append({
            "date": day, "time": tm, "open": o, "high": hi,
            "low": lo, "close": c, "volume": 1000.0,
        })
    return candles


# Breakeven stop activates only after a completed candle reaches +1R.
def short_day():
    base = make_candles("2026-11-02")
    # Create a breakout and an entry; trigger +1R, then return to entry on next candle.
    base[6].update({"open": 100.0, "high": 102.0, "low": 99.9, "close": 101.0})
    base[7].update({"open": 101.0, "high": 102.7, "low": 100.8, "close": 102.0})
    base[8].update({"open": 102.0, "high": 102.2, "low": 100.9, "close": 101.5})
    return base


# Test sweep date grouping/split, output file, and that it does not journal trades.
tmp = Path(tempfile.mkdtemp())
old_fetch = pt.fetch_intraday_range
old_safe = pt._safe_path
old_workspace = pt.WORKSPACE
try:
    pt.WORKSPACE = tmp
    pt._safe_path = lambda name: tmp / name
    dates = [f"2026-11-{day:02d}" for day in range(2, 8)]
    def fake_fetch(symbol, days=30):
        return {day: make_candles(day) for day in dates}
    pt.fetch_intraday_range = fake_fetch

    summary, messages = sweep_parameters(["AAA", "BBB"], 30)
    assert summary["sessions"] == 6, summary
    assert summary["train_sessions"] == 4 and summary["test_sessions"] == 2, summary
    assert summary["best_or_minutes"] in (5, 15, 30), summary
    assert summary["best_rr"] in (1.0, 1.5, 2.0), summary
    assert (tmp / "sweep_results.csv").exists()
    assert not (tmp / "paper_journal.csv").exists(), "sweep must not alter paper journal"
finally:
    pt.fetch_intraday_range = old_fetch
    pt._safe_path = old_safe
    pt.WORKSPACE = old_workspace

print("SWEEP TESTS PASSED")
