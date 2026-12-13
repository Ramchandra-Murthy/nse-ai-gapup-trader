"""ORB + VWAP intraday PAPER trading (simulation only: no broker, no real orders).

Rules (all configurable in Config):
  * Opening range (OR) = first `or_candles` 5-minute candles (09:15-09:30 IST by default).
  * LONG  when a candle closes above OR high AND above VWAP.
    SHORT when a candle closes below OR low  AND below VWAP.
  * Entry at the NEXT candle's open (no look-ahead). One trade per symbol per day.
  * Stop = opposite side of the OR (trade skipped if that is wider than max_stop_pct).
  * Target = rr x risk. Forced exit at exit_time. If stop and target are both touched
    in the same candle we assume the STOP was hit first (conservative).
  * Position size: risk_pct of capital / risk per share, capped by capital x max_leverage.
  * Costs: cost_pct of traded value per round trip (brokerage, taxes, slippage estimate).
"""
import csv
import math
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

from .builtin_tools import WORKSPACE, _safe_path
from .tools import tool


@dataclass
class Config:
    capital: float = 100000.0
    risk_pct: float = 1.0
    max_leverage: float = 1.0
    or_candles: int = 3
    rr: float = 1.5
    max_stop_pct: float = 2.0
    cost_pct: float = 0.05
    last_entry_time: str = "14:30"
    exit_time: str = "15:15"
    allow_short: bool = True
    breakeven: bool = False
    breakeven_trigger_r: float = 1.0


JOURNAL_FIELDS = ["date", "symbol", "side", "entry_time", "entry", "stop", "target", "qty",
                  "exit_time", "exit", "exit_reason", "gross_pnl", "costs", "net_pnl", "r_multiple",
                  "or_high", "or_low"]


def fetch_intraday(symbol: str, date: Optional[str] = None) -> List[dict]:
    """5-minute candles for one NSE symbol and one day (default: latest available day).
    Replaced by a fake in tests."""
    import yfinance as yf
    ticker = symbol.upper().strip()
    if not ticker.endswith((".NS", ".BO")):
        ticker += ".NS"
    if date:
        d = datetime.strptime(date, "%Y-%m-%d")
        df = yf.Ticker(ticker).history(start=d.strftime("%Y-%m-%d"),
                                       end=(d + timedelta(days=1)).strftime("%Y-%m-%d"),
                                       interval="5m", auto_adjust=False)
    else:
        df = yf.Ticker(ticker).history(period="5d", interval="5m", auto_adjust=False)
    rows = []
    for ts, r in df.iterrows():
        if any(v != v for v in (r["Open"], r["High"], r["Low"], r["Close"])):
            continue
        ts = ts.tz_convert("Asia/Kolkata") if ts.tzinfo else ts
        rows.append({"date": ts.strftime("%Y-%m-%d"), "time": ts.strftime("%H:%M"),
                     "open": float(r["Open"]), "high": float(r["High"]), "low": float(r["Low"]),
                     "close": float(r["Close"]), "volume": float(r["Volume"] or 0)})
    if not date and rows:
        last_day = max(r["date"] for r in rows)
        rows = [r for r in rows if r["date"] == last_day]
    return rows


def fetch_intraday_range(symbol: str, days: int = 30) -> dict:
    """5-minute candles for the last `days` calendar days, grouped by date: {date: [candles]}.
    One download per symbol (fast). Yahoo keeps only ~60 days. Replaced by a fake in tests."""
    import yfinance as yf
    ticker = symbol.upper().strip()
    if not ticker.endswith((".NS", ".BO")):
        ticker += ".NS"
    days = max(1, min(days, 58))
    end = datetime.now() + timedelta(days=1)
    df = yf.Ticker(ticker).history(start=(end - timedelta(days=days + 1)).strftime("%Y-%m-%d"),
                                   end=end.strftime("%Y-%m-%d"), interval="5m", auto_adjust=False)
    by_day: dict = {}
    for ts, r in df.iterrows():
        if any(v != v for v in (r["Open"], r["High"], r["Low"], r["Close"])):
            continue
        ts = ts.tz_convert("Asia/Kolkata") if ts.tzinfo else ts
        by_day.setdefault(ts.strftime("%Y-%m-%d"), []).append(
            {"date": ts.strftime("%Y-%m-%d"), "time": ts.strftime("%H:%M"),
             "open": float(r["Open"]), "high": float(r["High"]), "low": float(r["Low"]),
             "close": float(r["Close"]), "volume": float(r["Volume"] or 0)})
    return by_day


def backfill(symbols: List[str], days: int = 30, cfg: Config = None):
    """Replay many past days for many symbols and journal every trade.
    Skips today's unfinished session. Returns (trades, msgs, added)."""
    cfg = cfg or Config()
    today = datetime.now().strftime("%Y-%m-%d")
    trades, msgs = [], []
    for s in symbols:
        try:
            by_day = fetch_intraday_range(s, days)
        except Exception as e:
            msgs.append(f"{s}: could not fetch data ({e})")
            continue
        if not by_day:
            msgs.append(f"{s}: no intraday data returned")
            continue
        n = 0
        for d in sorted(by_day):
            if d >= today:
                continue
            t = simulate_day(s, by_day[d], cfg)
            if t:
                trades.append(t)
                n += 1
        msgs.append(f"{s}: {len(by_day)} day(s) of data, {n} trade(s)")
    added = append_trades(trades)
    return trades, msgs, added



def _trade_metrics(trades: List[dict]) -> dict:
    """Metrics for a chronological set of simulated trades; drawdown uses daily P&L."""
    if not trades:
        return {
            "trades": 0, "win_rate_pct": 0.0, "gross_pnl": 0.0, "costs": 0.0,
            "net_pnl": 0.0, "avg_r": 0.0, "profit_factor": None,
            "max_drawdown": 0.0,
        }
    pnls = [float(t["net_pnl"]) for t in trades]
    gross = sum(float(t["gross_pnl"]) for t in trades)
    costs = sum(float(t["costs"]) for t in trades)
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p < 0]
    daily = {}
    for t in trades:
        daily[t["date"]] = daily.get(t["date"], 0.0) + float(t["net_pnl"])
    equity = peak = max_dd = 0.0
    for day in sorted(daily):
        equity += daily[day]
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    return {
        "trades": len(trades),
        "win_rate_pct": round(len(winners) / len(trades) * 100, 1),
        "gross_pnl": round(gross, 2),
        "costs": round(costs, 2),
        "net_pnl": round(sum(pnls), 2),
        "avg_r": round(sum(float(t["r_multiple"]) for t in trades) / len(trades), 4),
        "profit_factor": round(sum(winners) / abs(sum(losers)), 3) if losers else None,
        "max_drawdown": round(max_dd, 2),
    }


def sweep_parameters(symbols: List[str], days: int = 30):
    """Run a train/test parameter sweep without writing trades to the paper journal.

    All symbols from a given date stay in the same chronological split. The best
    setting is selected using training net P&L only, then evaluated once on test dates.
    """
    days = max(1, min(int(days), 58))
    by_symbol_day = {}
    messages = []
    all_dates = set()
    today = datetime.now().strftime("%Y-%m-%d")

    for symbol in symbols:
        try:
            grouped = fetch_intraday_range(symbol, days)
        except Exception as exc:
            messages.append(f"{symbol}: fetch failed: {exc}")
            continue
        usable = 0
        for session_date, candles in grouped.items():
            if session_date >= today:
                continue
            candles = sorted(candles, key=lambda c: c["time"])
            # Avoid scoring truncated sessions: the strategy's time exit is 15:15.
            if not candles or candles[-1]["time"] < "15:15":
                continue
            by_symbol_day[(session_date, symbol)] = candles
            all_dates.add(session_date)
            usable += 1
        messages.append(f"{symbol}: {usable} complete historical session(s)")

    dates = sorted(all_dates)
    if len(dates) < 6:
        raise ValueError(
            f"Only {len(dates)} complete sessions available; need at least 6 "
            "for a minimally useful chronological train/test split."
        )

    split_at = max(1, min(len(dates) - 1, int(len(dates) * 2 / 3)))
    train_dates = set(dates[:split_at])
    test_dates = set(dates[split_at:])

    base = Config()
    grid = [
        Config(**{**asdict(base), "or_candles": or_n, "rr": rr,
                 "breakeven": be, "breakeven_trigger_r": 1.0})
        for or_n in (1, 3, 6)
        for rr in (1.0, 1.5, 2.0)
        for be in (False, True)
    ]

    def run_for(config: Config, selected_dates: set) -> List[dict]:
        out = []
        for (session_date, symbol), candles in sorted(by_symbol_day.items()):
            if session_date not in selected_dates:
                continue
            trade = simulate_day(symbol, candles, config)
            if trade:
                out.append(trade)
        return sorted(out, key=lambda t: (t["date"], t["symbol"]))

    scored = []
    report_rows = []
    for config in grid:
        train_trades = run_for(config, train_dates)
        metrics = _trade_metrics(train_trades)
        scored.append((config, metrics, train_trades))
        report_rows.append({
            "role": "candidate_train",
            "or_minutes": config.or_candles * 5,
            "rr": config.rr,
            "breakeven": config.breakeven,
            "breakeven_trigger_r": config.breakeven_trigger_r,
            "split": f"{dates[0]}..{dates[split_at - 1]}",
            **metrics,
        })

    # Baseline is the existing production setting; it is not journaled.
    baseline = Config()
    baseline_train = run_for(baseline, train_dates)
    baseline_test = run_for(baseline, test_dates)
    baseline_train_metrics = _trade_metrics(baseline_train)
    baseline_test_metrics = _trade_metrics(baseline_test)

    eligible = [item for item in scored if item[1]["trades"] >= 5]
    selection_pool = eligible or scored
    best_config, best_train_metrics, _ = max(
        selection_pool,
        key=lambda item: (
            item[1]["net_pnl"],
            item[1]["profit_factor"] if item[1]["profit_factor"] is not None else -1,
            item[1]["avg_r"],
        ),
    )
    best_test = run_for(best_config, test_dates)
    best_test_metrics = _trade_metrics(best_test)

    report_rows.extend([
        {
            "role": "baseline_train", "or_minutes": 15, "rr": 1.5,
            "breakeven": False, "breakeven_trigger_r": 1.0,
            "split": f"{dates[0]}..{dates[split_at - 1]}",
            **baseline_train_metrics,
        },
        {
            "role": "baseline_test", "or_minutes": 15, "rr": 1.5,
            "breakeven": False, "breakeven_trigger_r": 1.0,
            "split": f"{dates[split_at]}..{dates[-1]}",
            **baseline_test_metrics,
        },
        {
            "role": "selected_test", "or_minutes": best_config.or_candles * 5,
            "rr": best_config.rr, "breakeven": best_config.breakeven,
            "breakeven_trigger_r": best_config.breakeven_trigger_r,
            "split": f"{dates[split_at]}..{dates[-1]}",
            **best_test_metrics,
        },
    ])

    report_path = _safe_path("sweep_results.csv")
    if report_rows:
        with report_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report_rows[0]))
            writer.writeheader()
            writer.writerows(report_rows)

    summary = {
        "sessions": len(dates),
        "train_sessions": len(train_dates),
        "test_sessions": len(test_dates),
        "symbols": len({symbol for _, symbol in by_symbol_day}),
        "best_or_minutes": best_config.or_candles * 5,
        "best_rr": best_config.rr,
        "best_breakeven": best_config.breakeven,
        "best_train": best_train_metrics,
        "selected_test": best_test_metrics,
        "baseline_train": baseline_train_metrics,
        "baseline_test": baseline_test_metrics,
        "report_path": str(report_path),
        "warning": (
            "Fewer than 5 training trades were available for every setting; "
            "the highest training net P&L was selected anyway."
            if not eligible else
            "Selection used training data only. Test results were not used to choose settings."
        ),
    }
    return summary, messages

def simulate_day(symbol: str, candles: List[dict], cfg: Config = Config()) -> Optional[dict]:
    """Run the ORB+VWAP rules on one day of candles. Returns a trade dict or None."""
    if len(candles) <= cfg.or_candles + 1:
        return None
    or_part = candles[:cfg.or_candles]
    or_high = max(c["high"] for c in or_part)
    or_low = min(c["low"] for c in or_part)

    pv = vol = 0.0
    vwaps = []
    for c in candles:
        typical = (c["high"] + c["low"] + c["close"]) / 3
        pv += typical * c["volume"]
        vol += c["volume"]
        vwaps.append(pv / vol if vol else c["close"])

    side = None
    entry_idx = None
    for i in range(cfg.or_candles, len(candles) - 1):
        c = candles[i]
        if c["time"] > cfg.last_entry_time:
            break
        if c["close"] > or_high and c["close"] > vwaps[i]:
            side, entry_idx = "LONG", i + 1
            break
        if cfg.allow_short and c["close"] < or_low and c["close"] < vwaps[i]:
            side, entry_idx = "SHORT", i + 1
            break
    if side is None:
        return None

    direction = 1 if side == "LONG" else -1
    entry = candles[entry_idx]["open"]
    stop = or_low if side == "LONG" else or_high
    risk = (entry - stop) * direction
    if risk <= 0 or risk / entry * 100 > cfg.max_stop_pct:
        return None  # stop on wrong side of entry (gap through range) or too wide
    target = entry + direction * cfg.rr * risk
    qty = math.floor(min(cfg.capital * cfg.risk_pct / 100 / risk,
                         cfg.capital * cfg.max_leverage / entry))
    if qty < 1:
        return None

    exit_price, exit_time, reason = None, None, None
    active_stop = stop
    breakeven_active = False
    breakeven_trigger = entry + direction * cfg.breakeven_trigger_r * risk
    for c in candles[entry_idx:]:
        if c["time"] >= cfg.exit_time:
            exit_price, exit_time, reason = c["open"], c["time"], "time_exit"
            break
        stop_hit = c["low"] <= active_stop if side == "LONG" else c["high"] >= active_stop
        target_hit = c["high"] >= target if side == "LONG" else c["low"] <= target
        if stop_hit:  # checked first: conservative when stop and target touch same candle
            exit_price, exit_time, reason = active_stop, c["time"], (
                "breakeven" if breakeven_active else "stop"
            )
            break
        if target_hit:
            exit_price, exit_time, reason = target, c["time"], "target"
            break
        # Activate the breakeven stop only AFTER this candle has completed. This avoids
        # assuming an intrabar price sequence that 5-minute OHLC data cannot establish.
        if cfg.breakeven and not breakeven_active:
            reached = c["high"] >= breakeven_trigger if side == "LONG" else c["low"] <= breakeven_trigger
            if reached:
                active_stop = entry
                breakeven_active = True
    if exit_price is None:
        last = candles[-1]
        exit_price, exit_time, reason = last["close"], last["time"], "end_of_data"

    gross = (exit_price - entry) * direction * qty
    costs = (entry + exit_price) * qty * cfg.cost_pct / 100
    net = gross - costs
    return {"date": candles[0]["date"], "symbol": symbol.upper(), "side": side,
            "entry_time": candles[entry_idx]["time"], "entry": round(entry, 2),
            "stop": round(stop, 2), "target": round(target, 2), "qty": qty,
            "exit_time": exit_time, "exit": round(exit_price, 2), "exit_reason": reason,
            "gross_pnl": round(gross, 2), "costs": round(costs, 2), "net_pnl": round(net, 2),
            "r_multiple": round(gross / (risk * qty), 2),
            "or_high": round(or_high, 2), "or_low": round(or_low, 2)}


def journal_path() -> Path:
    return _safe_path("paper_journal.csv")


def read_journal() -> List[dict]:
    p = journal_path()
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_trades(trades: List[dict]) -> int:
    """Add trades to the journal, skipping (date, symbol) pairs already recorded."""
    existing = {(r["date"], r["symbol"]) for r in read_journal()}
    new = [t for t in trades if (t["date"], t["symbol"]) not in existing]
    if new:
        p = journal_path()
        is_new = not p.exists()
        with p.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=JOURNAL_FIELDS)
            if is_new:
                w.writeheader()
            w.writerows(new)
    return len(new)


def compute_stats(rows: List[dict]) -> dict:
    if not rows:
        return {"trades": 0}
    pnls = [float(r["net_pnl"]) for r in rows]
    rs = [float(r["r_multiple"]) for r in rows]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    # Drawdown must follow chronological daily equity, not CSV row order (which may
    # be grouped by symbol after a multi-symbol backfill).
    daily = {}
    for row in rows:
        day = row.get("date", "")
        daily[day] = daily.get(day, 0.0) + float(row["net_pnl"])
    equity = peak = max_dd = 0.0
    for day in sorted(daily):
        equity += daily[day]
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    return {"trades": len(pnls), "win_rate_pct": round(len(wins) / len(pnls) * 100, 1),
            "total_net_pnl": round(sum(pnls), 2), "avg_r": round(sum(rs) / len(rs), 4),
            "profit_factor": round(sum(wins) / abs(sum(losses)), 2) if losses and sum(losses) else None,
            "max_drawdown": round(max_dd, 2), "best_trade": round(max(pnls), 2),
            "worst_trade": round(min(pnls), 2)}


def run_session(symbols: List[str], date: Optional[str] = None, cfg: Config = Config()):
    """Simulate + journal. Returns (trades, messages)."""
    trades, msgs = [], []
    for s in symbols:
        try:
            candles = fetch_intraday(s, date)
        except Exception as e:
            msgs.append(f"{s}: could not fetch data ({e})")
            continue
        if not candles:
            msgs.append(f"{s}: no intraday data (market closed or too old; Yahoo keeps ~60 days)")
            continue
        t = simulate_day(s, candles, cfg)
        if t:
            trades.append(t)
        else:
            msgs.append(f"{s} ({candles[0]['date']}): no valid ORB+VWAP setup")
    added = append_trades(trades)
    return trades, msgs, added


# ---------- tools the agent can call ----------
@tool
def run_paper_session(symbols: str, date: str = "") -> str:
    """Simulate the ORB+VWAP paper-trading strategy for comma-separated NSE symbols on one
    day (YYYY-MM-DD, blank = latest trading day) and record trades in the journal. Paper only."""
    syms = [s.strip() for s in symbols.split(",") if s.strip()]
    trades, msgs, added = run_session(syms, date or None)
    lines = [f"{t['date']} {t['symbol']} {t['side']} entry {t['entry']} stop {t['stop']} target {t['target']} "
             f"qty {t['qty']} -> exit {t['exit']} ({t['exit_reason']}) net P&L {t['net_pnl']} ({t['r_multiple']}R)"
             for t in trades]
    return "\n".join(lines + msgs + [f"{added} new trade(s) saved to journal"])


@tool
def journal_stats() -> str:
    """Overall paper-trading statistics from the journal: win rate, net P&L, average R,
    profit factor, max drawdown."""
    return str(compute_stats(read_journal()))


@tool
def read_journal_rows(last_n: int = 20) -> str:
    """Show the most recent paper trades from the journal."""
    rows = read_journal()[-last_n:]
    return "\n".join(f"{r['date']} {r['symbol']} {r['side']} {r['entry']}->{r['exit']} {r['exit_reason']} "
                     f"net {r['net_pnl']} ({r['r_multiple']}R)" for r in rows) or "Journal is empty"
