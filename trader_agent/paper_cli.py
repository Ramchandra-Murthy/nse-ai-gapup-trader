"""ORB + VWAP paper trading.  (Simulation only, no real orders.)
  python -m trader_agent paper run                       -> simulate latest trading day for candidates.csv symbols
  python -m trader_agent paper run --date 2026-12-11     -> a specific past day (Yahoo keeps ~60 days of 5m data)
  python -m trader_agent paper run --symbols RELIANCE,TCS
  python -m trader_agent paper backfill --days 30        -> replay the last 30 days for all symbols (max ~58)
  python -m trader_agent paper stats                     -> numbers from the journal
  python -m trader_agent paper review                    -> AI agent writes a review of the journal
  python -m trader_agent paper sweep --days 30            -> train/test parameter sweep (does not alter journal)
"""
import argparse
import asyncio
import os

from dotenv import load_dotenv

from trader_agent.core import Agent, LlmClient
from trader_agent.core.builtin_tools import WORKSPACE
from trader_agent.core.paper_trading import (
    backfill, compute_stats, journal_stats, read_journal,
    read_journal_rows, run_session, sweep_parameters,
)

REVIEW_PROMPT = """The strategy ALREADY has a stop (other side of the 15-min opening range), a 1.5R target, a 15:15 time exit, VWAP filter, 0.05% round-trip costs and 1% risk sizing; do not suggest adding those. You review a PAPER-trading journal of an ORB + VWAP intraday strategy on Indian stocks.
Call journal_stats and read_journal_rows (last_n=30). Then write a short Markdown review: headline numbers; what worked (by side LONG/SHORT, exit reason); what did not; 2-3 concrete things to test next (e.g. different rr, OR length, filters).
Rules: use only numbers from the tools. If there are fewer than 30 trades say clearly that the sample is too small to conclude anything. This is simulation, not advice. Never suggest placing real orders."""


def load_symbols() -> list:
    """Default symbols: the analyser's newest scan (data/scans); else <workspace>/candidates.csv."""
    from nse_ai_trader.config import Config
    scans = sorted(Config().scans_dir.glob("scan_*.csv"))
    if scans:
        import pandas as pd
        return pd.read_csv(scans[-1])["symbol"].dropna().astype(str).tolist()
    p = WORKSPACE / "candidates.csv"
    import csv
    with p.open(newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        cols = {c.lower().strip(): c for c in r.fieldnames}
        key = next(cols[k] for k in ("symbol", "ticker", "stock") if k in cols)
        return [row[key].strip() for row in r if row[key].strip()]


async def review():
    load_dotenv()
    agent = Agent(model=LlmClient(os.getenv("MODEL", "gemini/gemini-2.5-flash")), name="reviewer",
                  tools=[journal_stats, read_journal_rows], instructions=REVIEW_PROMPT, max_steps=8)
    r = await agent.run("Review my paper trading journal.", verbose=False)
    print(r.output)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m trader_agent paper")
    ap.add_argument("command", choices=["run", "stats", "review", "backfill", "sweep"])
    ap.add_argument("--date")
    ap.add_argument("--symbols")
    ap.add_argument("--days", type=int, default=30)
    a = ap.parse_args(argv)
    if a.command in ("run", "backfill", "sweep"):
        from trader_agent.risk_policy import POLICY as P
        print(f"Risk policy (central, human-edited only): capital Rs {P.capital:,.0f} | max risk/trade Rs "
              f"{P.max_risk_per_trade:,.0f} incl. costs+slippage | max {P.max_trades_per_day} trades/day | "
              f"shorts {'ON' if P.allow_short else 'OFF'} | leverage {P.max_leverage}x | costs {P.cost_pct}% round trip "
              f"+ {P.slippage_pct}% slippage/side\n")
    if a.command == "run":
        symbols = [s.strip() for s in a.symbols.split(",")] if a.symbols else load_symbols()
        trades, msgs, added = run_session(symbols, a.date)
        for t in trades:
            print(f"{t['date']} {t['symbol']:<10} {t['side']:<5} in {t['entry']} @{t['entry_time']}  "
                  f"out {t['exit']} @{t['exit_time']} ({t['exit_reason']})  net {t['net_pnl']:+}  {t['r_multiple']}R")
        for m in msgs:
            print(m)
        print(f"\n{added} new trade(s) saved to {WORKSPACE / 'paper_journal.csv'}")
    elif a.command == "backfill":
        symbols = [s.strip() for s in a.symbols.split(",")] if a.symbols else load_symbols()
        trades, msgs, added = backfill(symbols, a.days)
        for m in msgs:
            print(m)
        print(f"\n{len(trades)} trade(s) simulated, {added} new saved to {WORKSPACE / 'paper_journal.csv'}")

    elif a.command == "sweep":
        symbols = [s.strip() for s in a.symbols.split(",") if s.strip()] if a.symbols else load_symbols()
        try:
            summary, messages = sweep_parameters(symbols, a.days)
        except Exception as exc:
            ap.error(str(exc))
        for message in messages:
            print(message)
        print("\nCHRONOLOGICAL PARAMETER SWEEP (simulation only)")
        print(f"Sessions: {summary['sessions']} | train: {summary['train_sessions']} | test: {summary['test_sessions']}")
        print(f"Symbols: {summary['symbols']}")
        print("\nSelected using TRAIN data only:")
        print(f"  OR: {summary['best_or_minutes']} min | RR: {summary['best_rr']} | breakeven: {summary['best_breakeven']}")
        for label in ("best_train", "selected_test", "baseline_train", "baseline_test"):
            print(f"\n{label}:")
            for key, value in summary[label].items():
                print(f"  {key}: {value}")
        print(f"\nReport saved to: {summary['report_path']}")
        print(f"NOTE: {summary['warning']}")
    elif a.command == "stats":
        for k, v in compute_stats(read_journal()).items():
            print(f"{k:>16}: {v}")
    else:
        asyncio.run(review())


if __name__ == "__main__":
    main()
