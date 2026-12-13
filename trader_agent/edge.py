"""Does the scanner add anything? Uses YOUR recorded snapshots (data/snapshots/snap_<date>.csv.gz).

For every recorded day we "enter" at the first price seen at/after `entry` and "exit" at the last price seen
at/before `exit_`, net of the repo's cost model, and compare two baskets of LIQUID GAP-UPS (the only stocks the
model is trained on and the scanner ranks):

  baseline  every liquid gap-up
  picks     the `top_n` gap-ups with the highest model probability

The paired daily difference (picks - baseline) and its t-statistic say whether the model's ranking helps.
Liquidity is judged on CUMULATIVE traded value at entry (last price x the day's running-maximum volume, which also
tolerates the occasional volume dip in Yahoo's feed). Both baskets use exactly the same eligible stocks.

A positive t-statistic alone is not an edge. The verdict says "beat" only with >= 20 days AND t > 2 AND the 95%
confidence interval of the mean daily excess above zero AND a positive excess in BOTH chronological halves (the weaker half at least a quarter of the overall mean).
Pure pandas: no network, no LLM.
"""
from __future__ import annotations

import math

import pandas as pd

from nse_ai_trader.config import Config
from nse_ai_trader.costmodel import round_trip_cost_frac


def _mins(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def scanner_edge(snaps: pd.DataFrame, cfg: Config, entry: str = "09:45", exit_: str = "15:15",
                 min_gap_pct: float = 0.5, top_n: int = 10, min_turnover: float = 1e7):
    """snaps = load_snapshots(cfg) (needs columns date, minute, symbol, open, last, volume, prev_close, prob).
    Returns (daily DataFrame, summary dict)."""
    cost = round_trip_cost_frac(cfg)
    e0, x1 = _mins(entry), _mins(exit_)
    rows = []
    if snaps is None or snaps.empty:
        return pd.DataFrame(), {"days": 0, "verdict": "No snapshots recorded yet. Run the dashboard during market hours."}
    for day, d in snaps.groupby("date"):
        d = d.sort_values("minute").copy()
        d["vol_cum"] = d.groupby("symbol")["volume"].cummax()          # cumulative volume, robust to feed dips
        ent = d[(d["minute"] >= e0) & (d["minute"] <= e0 + 10)].sort_values("minute").groupby("symbol").first()
        ex = d[(d["minute"] <= x1) & (d["minute"] >= x1 - 20)].sort_values("minute").groupby("symbol").last()
        j = ent.join(ex[["last"]], rsuffix="_exit", how="inner").dropna(
            subset=["open", "prev_close", "last", "last_exit"])
        j = j[(j["last"] >= cfg.min_price) & (j["last"] * j["vol_cum"] >= min_turnover)]
        j["gap"] = (j["open"] / j["prev_close"] - 1) * 100
        j = j[(j["gap"] >= min_gap_pct) & (j["gap"] <= cfg.max_gap_pct)]
        j["ret"] = j["last_exit"] / j["last"] - 1 - cost
        p = j.dropna(subset=["prob"])
        if len(j) < 3 or len(p) < top_n:
            continue
        picks = p.sort_values("prob", ascending=False).head(top_n)
        rows.append({"date": day, "gapups": len(j), "baseline_%": 100 * j["ret"].mean(),
                     "picks_%": 100 * picks["ret"].mean()})
    daily = pd.DataFrame(rows)
    if daily.empty:
        return daily, {"days": 0, "verdict": "Not enough liquid gap-ups with model probabilities on the recorded days."}
    daily["diff_%"] = daily["picks_%"] - daily["baseline_%"]
    n = len(daily)
    diff = daily["diff_%"]
    sd = diff.std(ddof=1) if n > 1 else float("nan")
    t = diff.mean() / (sd / math.sqrt(n)) if n > 1 and math.isfinite(sd) else float("nan")
    ci = (float("nan"), float("nan"))
    if n > 1 and math.isfinite(sd):
        try:
            from scipy.stats import t as tdist
            crit = float(tdist.ppf(0.975, n - 1))
        except Exception:
            crit = 1.96
        half = crit * sd / math.sqrt(n)
        ci = (diff.mean() - half, diff.mean() + half)
    half_n = n // 2
    first, second = (diff.iloc[:half_n].mean(), diff.iloc[half_n:].mean()) if n >= 2 else (float("nan"),) * 2
    if n < 20:
        verdict = (f"Only {n} recorded day(s): anecdotal. Do not conclude anything; keep the dashboard recording "
                   f"until there are at least 20 days.")
    elif math.isfinite(t) and t > 2 and ci[0] > 0 and min(first, second) >= 0.25 * diff.mean() > 0:
        verdict = ("Picks beat the all-gap-ups baseline: t-stat above 2, 95% interval above zero, positive in both "
                   "halves. Still only a research result: costs, slippage and regime change can erase it.")
    elif math.isfinite(t) and t > 2:
        verdict = ("Positive on average but NOT robust: the interval includes zero or the two chronological halves "
                   "disagree. Do not treat as an edge.")
    else:
        verdict = "No evidence that the model's top picks beat simply buying all liquid gap-ups."
    r = lambda x: round(float(x), 3) if math.isfinite(float(x)) else None
    summary = {"valid_days": n, "days": n, "avg_baseline_%": r(daily["baseline_%"].mean()),
               "avg_picks_%": r(daily["picks_%"].mean()), "avg_diff_%": r(diff.mean()),
               "median_diff_%": r(diff.median()), "ci95_diff_%": (r(ci[0]), r(ci[1])),
               "t_stat": round(t, 2) if math.isfinite(t) else None,
               "first_half_diff_%": r(first), "second_half_diff_%": r(second),
               "days_picks_beat_baseline": int((diff > 0).sum()),
               "entry": entry, "exit": exit_, "top_n": top_n, "min_gap_%": min_gap_pct, "verdict": verdict}
    return daily, summary
