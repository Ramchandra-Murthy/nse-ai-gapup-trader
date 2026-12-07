"""Daily paper-trading loop: scan at the open -> enter flagged names -> manage stops/targets -> square off."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
import time as _time
from datetime import datetime

import pandas as pd

from .broker import PaperBroker
from .config import IST, MARKET_OPEN, Config
from .costmodel import passes_cost_gate
from .data import today_bars
from .metrics import trade_report
from .monitor import period_limits_breached
from .risk import RiskManager
from .scanner import Scanner
from .watchlist import Watchlist

log = logging.getLogger(__name__)


class Engine:
    def __init__(self, cfg: Config, provider, model, broker: PaperBroker, watchlist: Watchlist,
                 universe: list[str]):
        self.cfg, self.provider, self.broker = cfg, provider, broker
        self.watchlist, self.universe = watchlist, universe
        self.scanner = Scanner(provider, model, cfg)
        self.risk = RiskManager(cfg)
        self.marks: dict[str, float] = {}
        self.halted = False

    # ------------------------------------------------------------------ pnl
    def day_pnl(self) -> float:
        return self.broker.realized_pnl + self.broker.unrealized_pnl(self.marks)

    # ------------------------------------------------------------------ 09:15 scan + entries
    def scan_and_enter(self, now: datetime) -> pd.DataFrame:
        scan = self.scanner.scan(self.universe, now=now)
        if scan.empty:
            log.info("Scan returned nothing (market closed / no data?)")
            return scan
        self.watchlist.auto_add(scan)
        if "signal" not in scan:
            return scan
        for _, r in scan[scan["signal"]].iterrows():
            if self.halted or not self.risk.can_enter(len(self.broker.positions), self.day_pnl()):
                break
            s = r["symbol"]
            if s in self.broker.positions or r["since_open_pct"] < 0:  # skip names already fading
                continue
            if not passes_cost_gate(self.cfg, r["atr_pct"]):          # cost model veto (Narang)
                log.info("Skip %s: round-trip cost too large relative to its stop", s)
                continue
            stop, target = self.risk.levels(r["price"], r["atr_pct"])
            equity = self.broker.equity(self.marks)
            qty = self.risk.size(r["price"], stop, self.broker.cash, equity)
            if qty > 0:
                self.broker.buy(s, qty, r["price"], stop, target, now, r["prob"])
                self.marks[s] = r["price"]
        return scan

    # ------------------------------------------------------------------ intraday management
    def manage(self, now: datetime) -> None:
        syms = list(self.broker.positions)
        if not syms:
            return
        bars = self.provider.intraday(syms, "1m")
        for s in syms:
            pos = self.broker.positions[s]
            tb = today_bars(bars.get(s), now.date())
            if tb.empty:
                continue
            self.marks[s] = float(tb["Close"].iloc[-1])
            after = tb[tb.index > pd.Timestamp(pos.entry_time).floor("min")]
            for ts, bar in after.iterrows():
                if bar["Low"] <= pos.stop:           # conservative: stop wins if both hit in one bar
                    self.broker.sell(s, pos.stop, ts.to_pydatetime(), "stop")
                    break
                if bar["High"] >= pos.target:
                    self.broker.sell(s, pos.target, ts.to_pydatetime(), "target")
                    break
        if self.risk.breached(self.day_pnl()):
            log.warning("Daily loss limit hit - flattening and halting for the day")
            self.halted = True
            self.square_off(now, "daily_loss_limit")

    def square_off(self, now: datetime, reason: str = "square_off") -> None:
        for s in list(self.broker.positions):
            self.broker.sell(s, self.marks.get(s, self.broker.positions[s].entry), now, reason)

    # ------------------------------------------------------------------ full day
    def run_day(self, clock=None, sleep=_time.sleep) -> pd.DataFrame:
        now_fn = clock.now if clock else (lambda: datetime.now(IST))
        d = now_fn().date()
        why = period_limits_breached(self.cfg)
        if why:
            log.warning("Not trading today: %s reached - take a break and review the model", why)
            self.halted = True
            return pd.DataFrame()
        start = datetime.combine(d, MARKET_OPEN, tzinfo=IST).replace(
            minute=MARKET_OPEN.minute + self.cfg.entry_delay_min)
        end = datetime.combine(d, self.cfg.square_off, tzinfo=IST)
        while now_fn() < start:
            sleep(min(30, max(1, (start - now_fn()).total_seconds())))
        scan = self.scan_and_enter(now_fn())
        print(scan.to_string(index=False) if not scan.empty else "No candidates.")
        while now_fn() < end and not self.halted:
            sleep(self.cfg.poll_seconds)
            self.manage(now_fn())
        self.square_off(now_fn())
        self.cfg.ensure_dirs()
        trades = pd.DataFrame(self.broker.closed)
        trades.to_csv(self.cfg.journal_dir / f"trades_{d}.csv", index=False)
        # Packt ch.10: record the strategy configuration with the results so a day can be reproduced
        (self.cfg.journal_dir / f"config_{d}.json").write_text(
            json.dumps(asdict(self.cfg), default=str, indent=2))
        if len(trades):
            print("\nPaper-trading report:", trade_report(trades))
        return trades
