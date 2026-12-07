"""Model health monitoring and retraining triggers (QuantInsti ch.8: retrain on capital loss or on accuracy
falling below a threshold; train after the close / at weekends; pause rather than trade a broken model).
Dolzhenko ch.2: daily, weekly and monthly loss limits."""
from __future__ import annotations

import logging

import pandas as pd

from .config import Config
from .metrics import performance
from .features import build_panel, liquid_subset
from .model import GapModel
from .store import load_store

log = logging.getLogger(__name__)


def journal_pnl(cfg: Config, last_n_days: int) -> float:
    """Realised paper P&L (Rs) summed over the last n journal files (one file per trading day)."""
    total = 0.0
    for f in sorted(cfg.journal_dir.glob("trades_*.csv"))[-last_n_days:]:
        try:
            df = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            continue
        if "pnl" in df:
            total += float(df["pnl"].sum())
    return total


def period_limits_breached(cfg: Config) -> str | None:
    if journal_pnl(cfg, 5) <= -cfg.weekly_loss_limit * cfg.capital:
        return "weekly loss limit"
    if journal_pnl(cfg, 21) <= -cfg.monthly_loss_limit * cfg.capital:
        return "monthly loss limit"
    return None


def live_signal_stats(cfg: Config, provider_name: str, label_thr: float = 0.002) -> dict:
    """Score past scan files: for each flagged signal, did the stock really close above its open?"""
    store = load_store(cfg, provider_name)
    seen, hits, rets = set(), [], []
    for f in sorted(cfg.scans_dir.glob("scan_*.csv")):
        day = pd.Timestamp(f.stem.split("_")[1])
        df = pd.read_csv(f)
        if "signal" not in df:
            continue
        for sym in df.loc[df["signal"].astype(bool), "symbol"]:
            key = (day, sym)
            bars = store.get(sym)
            if key in seen or bars is None or day not in bars.index:
                continue
            seen.add(key)
            r = float(bars.loc[day, "Close"] / bars.loc[day, "Open"] - 1)
            rets.append(r)
            hits.append(r > label_thr)
    n = len(hits)
    return {"signals_scored": n, "precision": sum(hits) / n if n else float("nan"),
            "avg_open_to_close_%": 100 * sum(rets) / n if n else float("nan")}


def should_retrain(cfg: Config, provider_name: str) -> tuple[bool, str]:
    s = live_signal_stats(cfg, provider_name)
    if s["signals_scored"] >= cfg.retrain_min_signals and s["precision"] < cfg.retrain_min_precision:
        return True, f"live precision {s['precision']:.2f} < {cfg.retrain_min_precision} over {s['signals_scored']} signals"
    if journal_pnl(cfg, 21) <= -cfg.retrain_loss_pct * cfg.capital:
        return True, "21-day paper P&L below the capital-loss cutoff"
    return False, "model healthy (or not enough live history yet)"


def retrain(cfg: Config, provider, universe: list[str], force: bool = False) -> str:
    from .scanner import Scanner
    need, why = should_retrain(cfg, provider.name)
    if not (need or force):
        return f"No retrain needed: {why}"
    hist = Scanner(provider, None, cfg).load_history(universe, pd.Timestamp.today().date(), refresh=True)
    GapModel().fit(build_panel(liquid_subset(hist, cfg.train_symbols))).save(cfg.model_path)
    return f"Retrained and saved ({'forced' if force and not need else why})"


def readiness(cfg: Config, provider_name: str, min_days: int = 20) -> list[tuple[str, bool, str]]:
    """Go-live checklist. Packt ch.10-11: paper trade for several days *until the metrics meet the
    requirements* before real money; thresholds from Bardol's ratings. PASS here is necessary, not sufficient."""
    daily = {}
    for f in sorted(cfg.journal_dir.glob("trades_*.csv")):
        try:
            df = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()
        daily[f.stem.split("_")[1]] = float(df["pnl"].sum()) if "pnl" in df and len(df) else 0.0
    s = pd.Series(daily, dtype=float) / cfg.capital
    p = performance(s) if len(s) else {}
    live = live_signal_stats(cfg, provider_name)
    checks = [(f"paper-traded days >= {min_days}", len(s) >= min_days, str(len(s)))]
    if p:
        checks += [("profit factor >= 1.5", p["profit_factor"] >= 1.5, f"{p['profit_factor']:.2f}"),
                   ("max drawdown < 10%", p["max_drawdown_%"] > -10, f"{p['max_drawdown_%']:.1f}%"),
                   ("sharpe >= 1", p["sharpe"] >= 1, f"{p['sharpe']:.2f}"),
                   ("t-stat > 2 (not luck)", p["t_stat"] > 2, f"{p['t_stat']:.2f}")]
    checks.append((f"live signal precision >= {cfg.retrain_min_precision} over >= {cfg.retrain_min_signals} signals",
                   live["signals_scored"] >= cfg.retrain_min_signals and live["precision"] >= cfg.retrain_min_precision,
                   f"{live['precision']:.2f} over {live['signals_scored']}"))
    return checks
