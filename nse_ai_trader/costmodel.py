"""Transaction-cost model (Narang, *Inside the Black Box*: a quant system has an alpha model, a risk model and a
transaction-cost model that feed portfolio construction; the cost model vetoes trades whose expected gain is
too small relative to what it costs to get in and out).

Here cost is measured in units of risk (R): round-trip costs + slippage divided by the stop distance.
A stock with a 0.5% stop and 0.2% round-trip cost gives up 0.4R before it has a chance to win -> skipped.
Used identically by the backtest and the live engine.
"""
from __future__ import annotations

import numpy as np

from .config import Config


def round_trip_cost_frac(cfg: Config) -> float:
    return (cfg.cost_bps_roundtrip + 2 * cfg.slippage_bps) / 1e4


def stop_distance_frac(cfg: Config, atr_pct):
    return np.maximum(cfg.stop_atr_mult * np.asarray(atr_pct, dtype=float), 0.004)


def cost_in_r(cfg: Config, atr_pct):
    return round_trip_cost_frac(cfg) / stop_distance_frac(cfg, atr_pct)


def passes_cost_gate(cfg: Config, atr_pct):
    """True where cost <= cfg.max_cost_r. NaN ATR -> False (unknown risk is not tradeable)."""
    return cost_in_r(cfg, atr_pct) <= cfg.max_cost_r
