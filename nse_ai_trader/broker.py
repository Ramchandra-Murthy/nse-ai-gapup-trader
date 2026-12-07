"""Brokers. PaperBroker is the only implemented one. A real broker (Zerodha Kite, Dhan, Upstox,
Angel One, ...) should subclass Broker; see LiveBrokerStub. Live trading is deliberately NOT wired up."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime


def indian_costs(buy_value: float, sell_value: float) -> float:
    """Approximate intraday equity charges (brokerage, STT, exchange, SEBI, stamp, GST).
    Rates change - verify against your broker's current contract note."""
    brokerage = min(20.0, 0.0003 * buy_value) + min(20.0, 0.0003 * sell_value)
    stt = 0.00025 * sell_value
    exch = 0.0000297 * (buy_value + sell_value)
    sebi = 1e-6 * (buy_value + sell_value)
    stamp = 0.00003 * buy_value
    gst = 0.18 * (brokerage + exch + sebi)
    return brokerage + stt + exch + sebi + stamp + gst


@dataclass
class Position:
    symbol: str
    qty: int
    entry: float
    stop: float
    target: float
    entry_time: datetime
    prob: float = float("nan")


class Broker(ABC):
    @abstractmethod
    def buy(self, symbol, qty, price, stop, target, ts, prob=float("nan")): ...

    @abstractmethod
    def sell(self, symbol, price, ts, reason): ...


class LiveBrokerStub(Broker):
    def buy(self, *a, **k):
        raise NotImplementedError("Live execution is not implemented. Paper-trade first; then implement "
                                  "this against your broker's API (and check current SEBI/NSE retail-algo rules).")

    sell = buy


class PaperBroker(Broker):
    def __init__(self, capital: float, slippage_bps: float = 5.0):
        self.cash = capital
        self.start_capital = capital
        self.slip = slippage_bps / 1e4
        self.positions: dict[str, Position] = {}
        self.closed: list[dict] = []

    def buy(self, symbol, qty, price, stop, target, ts, prob=float("nan")):
        fill = price * (1 + self.slip)
        qty = min(int(qty), int(self.cash // fill))
        if qty <= 0 or symbol in self.positions:
            return None
        self.cash -= fill * qty
        self.positions[symbol] = Position(symbol, qty, fill, stop, target, ts, prob)
        return self.positions[symbol]

    def sell(self, symbol, price, ts, reason):
        pos = self.positions.pop(symbol, None)
        if pos is None:
            return None
        fill = price * (1 - self.slip)
        buy_v, sell_v = pos.entry * pos.qty, fill * pos.qty
        charges = indian_costs(buy_v, sell_v)
        self.cash += sell_v - charges
        rec = {"symbol": symbol, "qty": pos.qty, "entry": round(pos.entry, 2), "exit": round(fill, 2),
               "entry_time": pos.entry_time.isoformat(timespec="seconds"),
               "exit_time": ts.isoformat(timespec="seconds"), "reason": reason, "prob": pos.prob,
               "charges": round(charges, 2), "pnl": round(sell_v - buy_v - charges, 2)}
        self.closed.append(rec)
        return rec

    @property
    def realized_pnl(self) -> float:
        return sum(t["pnl"] for t in self.closed)

    def unrealized_pnl(self, marks: dict[str, float]) -> float:
        return sum((marks.get(s, p.entry) - p.entry) * p.qty for s, p in self.positions.items())

    def equity(self, marks: dict[str, float]) -> float:
        return self.cash + sum(marks.get(s, p.entry) * p.qty for s, p in self.positions.items())
