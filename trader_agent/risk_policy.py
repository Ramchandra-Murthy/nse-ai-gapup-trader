"""Central risk policy for ALL paper trading in this package.

One place decides how much may be risked and deployed. Neither the LLM nor a strategy variant can loosen it:
callers can only make it *stricter* (paper_trading clamps every Config against POLICY), and the agent has no tool
that edits it. Only a human can change it, by editing `data/risk_policy.json`.

Defaults (the user's stated constraints): capital Rs 10,000, at most Rs 100 risked per trade INCLUDING costs and
slippage, at most 2 trades per day across all symbols, cash market (no leverage, no shorting).

Honest limit: "max risk" is a SIZING rule. If a stock gaps through its stop, the real loss can exceed it; the
simulator models that (it fills at the worse of stop and open) but it is not a guarantee.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class RiskPolicy:
    capital: float = 10_000.0
    max_risk_per_trade: float = 100.0      # rupees, including costs and slippage
    max_trades_per_day: int = 2            # across ALL symbols
    max_leverage: float = 1.0              # cash market
    allow_short: bool = False              # no shorting
    max_stop_pct: float = 2.0              # skip setups whose stop is wider than this % of price
    cost_pct: float = 0.10                 # ROUND-TRIP brokerage + STT + exchange + GST + stamp, % of traded value
    slippage_pct: float = 0.03             # adverse fill per side, % of price

    def friction_per_share(self, price: float) -> float:
        """Round-trip costs plus exit slippage per share (entry slippage is already in the fill price)."""
        return price * (self.cost_pct + self.slippage_pct) / 100.0

    def validate(self) -> "RiskPolicy":
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and (v < 0 or not math.isfinite(float(v))):
                raise ValueError(f"risk policy: {f.name} must be >= 0 (got {v})")
        if self.capital <= 0 or self.max_risk_per_trade <= 0 or self.max_trades_per_day < 1:
            raise ValueError("risk policy: capital, max_risk_per_trade and max_trades_per_day must be positive")
        return self


def load_policy(path: Optional[Path] = None) -> RiskPolicy:
    """Defaults, overridden by data/risk_policy.json if the HUMAN created one. Unknown keys are ignored."""
    p = Path(path) if path else Path("data") / "risk_policy.json"
    base = RiskPolicy()
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            ok = {k: v for k, v in raw.items() if k in {f.name for f in fields(RiskPolicy)}}
            base = replace(base, **ok)
        except Exception as e:  # a broken policy file must not silently loosen anything
            raise ValueError(f"Could not read {p}: {e}")
    return base.validate()


POLICY: RiskPolicy = load_policy()


def size_position(entry: float, risk_per_share: float, policy: RiskPolicy,
                  capital_available: Optional[float] = None) -> int:
    """Shares so that (stop distance + costs + slippage) x qty <= max risk, and notional <= capital x leverage."""
    if entry <= 0 or risk_per_share <= 0:
        return 0
    per_share_loss = risk_per_share + policy.friction_per_share(entry)
    cap = (policy.capital if capital_available is None else capital_available) * policy.max_leverage
    return max(0, math.floor(min(policy.max_risk_per_trade / per_share_loss, cap / entry)))


def worst_case_loss(qty: int, entry: float, risk_per_share: float, policy: RiskPolicy) -> float:
    return qty * (risk_per_share + policy.friction_per_share(entry))


def _rescale(trade: dict, new_qty: int) -> dict:
    """P&L is linear in quantity, so a smaller position scales gross/costs/net; R-multiple is unchanged."""
    f = new_qty / trade["qty"]
    t = dict(trade)
    t["qty"] = new_qty
    for k in ("gross_pnl", "costs", "net_pnl"):
        t[k] = round(trade[k] * f, 2)
    return t


def select_day_trades(trades: List[dict], policy: RiskPolicy) -> Tuple[List[dict], List[str]]:
    """Apply portfolio-wide limits to ONE day's candidate trades (all symbols).

    Trades are taken in the order they would really have triggered (entry time, then symbol), never by outcome.
    * at most `max_trades_per_day` trades;
    * capital is shared: while an earlier trade is still open, a later one only gets the capital that is free
      (its size is reduced; rejected if less than one share fits).
    """
    accepted: List[dict] = []
    rejected: List[str] = []
    for t in sorted(trades, key=lambda x: (x["entry_time"], x["symbol"])):
        if len(accepted) >= policy.max_trades_per_day:
            rejected.append(f"{t['symbol']} {t['date']}: skipped, {policy.max_trades_per_day} trade(s)/day limit reached")
            continue
        open_notional = sum(a["entry"] * a["qty"] for a in accepted if a["exit_time"] > t["entry_time"])
        free = policy.capital * policy.max_leverage - open_notional
        fit = math.floor(free / t["entry"]) if free > 0 else 0
        if fit < 1:
            rejected.append(f"{t['symbol']} {t['date']}: skipped, no free capital while another trade is open")
            continue
        if fit < t["qty"]:
            t = _rescale(t, fit)
        accepted.append(t)
    return accepted, rejected
