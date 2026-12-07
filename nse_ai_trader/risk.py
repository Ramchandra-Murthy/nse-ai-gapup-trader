from __future__ import annotations

from .config import Config


class RiskManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def levels(self, entry: float, atr_pct: float) -> tuple[float, float]:
        """ATR-based stop and R-multiple target (stop distance floored at 0.4% of price)."""
        dist = max(self.cfg.stop_atr_mult * (atr_pct or 0.0) * entry, 0.004 * entry)
        return entry - dist, entry + self.cfg.target_r * dist

    def size(self, entry: float, stop: float, cash: float, equity: float) -> int:
        risk_per_share = entry - stop
        if risk_per_share <= 0:
            return 0
        by_risk = equity * self.cfg.risk_per_trade / risk_per_share
        by_cap = equity * self.cfg.max_position_pct / entry
        return int(max(0, min(by_risk, by_cap, cash / entry)))

    def can_enter(self, n_open: int, day_pnl: float) -> bool:
        return (n_open < self.cfg.max_positions
                and day_pnl > -self.cfg.daily_loss_limit * self.cfg.capital)

    def breached(self, day_pnl: float) -> bool:
        return day_pnl <= -self.cfg.daily_loss_limit * self.cfg.capital
