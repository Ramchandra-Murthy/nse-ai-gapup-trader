"""Metrics. Classifier metrics follow QuantInsti ch.6 (accuracy is not enough: look at per-class
precision/recall and the confusion matrix). Strategy metrics follow Dolzhenko ch.2 (profit factor,
expected value, drawdown, recovery factor) plus annualised return and Sharpe (QuantInsti ch.7)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def classification_stats(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec > 0 else float("nan")
    return {"accuracy": (tp + tn) / max(1, len(y_true)), "precision_buy": prec, "recall_buy": rec,
            "f1_buy": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def max_drawdown(r: pd.Series) -> float:
    eq = (1 + r.fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def performance(r: pd.Series, periods: int = 252) -> dict:
    r = r.dropna()
    if r.empty:
        return {}
    eq = (1 + r).cumprod()
    total = float(eq.iloc[-1] - 1)
    dd = max_drawdown(r)
    wins, losses = r[r > 0], r[r < 0]
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else float("inf")
    return {"days": len(r),
            "total_return_%": total * 100,
            "annualised_%": ((1 + total) ** (periods / len(r)) - 1) * 100 if total > -1 else -100.0,
            "avg_daily_% (expectancy)": r.mean() * 100,
            "hit_rate_%": (r[r != 0] > 0).mean() * 100 if (r != 0).any() else float("nan"),   # days WITH trades only
            "active_days": int((r != 0).sum()),
            "exposure_%": (r != 0).mean() * 100,
            "profit_factor": float(pf),
            "sharpe": float(r.mean() / r.std() * np.sqrt(periods)) if r.std() > 0 else float("nan"),
            "max_drawdown_%": dd * 100,
            "recovery_factor": float(total / abs(dd)) if dd < 0 else float("inf"),
            "calmar": float(((1 + total) ** (periods / len(r)) - 1) / abs(dd)) if dd < 0 and total > -1 else float("inf"),
            "t_stat": float(r.mean() / r.std() * np.sqrt(len(r))) if r.std() > 0 else float("nan")}


def _grade(v: float, good: float, ok: float, higher_better: bool = True,
           labels=("very good", "good/acceptable", "review")) -> str:
    if v != v:
        return "n/a"
    a, b = (v >= good, v >= ok) if higher_better else (v <= good, v <= ok)
    return labels[0] if a else labels[1] if b else labels[2]


def scorecard(p: dict) -> pd.DataFrame:
    """Grade a performance dict against the rating thresholds in Bardol, ch.3 (annualised return, Sharpe,
    Calmar, max drawdown, t-stat, win rate, profit factor). Win rate counts only days with trades; a strategy
    with a 2R target can be healthy below 50% - read it together with profit factor and active_days."""
    if not p:
        return pd.DataFrame()
    rows = [("annualised_%", p["annualised_%"], _grade(p["annualised_%"], 10, 5)),
            ("sharpe", p["sharpe"], _grade(p["sharpe"], 1.5, 1.0)),
            ("calmar", p["calmar"], _grade(p["calmar"], 2, 1)),
            ("max_drawdown_%", p["max_drawdown_%"], _grade(abs(p["max_drawdown_%"]), 10, 20, False)),
            ("t_stat (>2 = significant)", p["t_stat"], "significant" if p["t_stat"] > 2 else "NOT significant"),
            ("hit_rate_%", p["hit_rate_%"], _grade(p["hit_rate_%"], 60, 50)),
            ("profit_factor", p["profit_factor"], _grade(p["profit_factor"], 2, 1.5))]
    return pd.DataFrame(rows, columns=["metric", "value", "verdict"]).set_index("metric")


def trade_report(t: pd.DataFrame) -> dict:
    """Packt ch.10 paper-trading metrics: P&L, max drawdown, trade counts, winners/losers, average win/loss."""
    if t is None or t.empty:
        return {"trades": 0}
    pnl = t.sort_values("exit_time")["pnl"].astype(float)
    cum = pnl.cumsum()
    w, l = pnl[pnl > 0], pnl[pnl < 0]
    return {"trades": len(pnl), "winners": len(w), "losers": len(l), "total_pnl": round(float(pnl.sum()), 2),
            "max_drawdown_rs": round(float((cum - cum.cummax()).min()), 2),
            "avg_win": round(float(w.mean()), 2) if len(w) else 0.0,
            "avg_loss": round(float(l.mean()), 2) if len(l) else 0.0,
            "long_trades": len(pnl), "short_trades": 0}
