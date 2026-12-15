"""Day-trade desk: opening-range-breakout (ORB) and VWAP-reclaim setups on 5-minute candles, with fixed risk limits
and a PAPER execution journal.

What it does
  * Every dashboard cycle it takes the most active liquid gainers, downloads today's 5-minute candles and looks for
    two long setups, using COMPLETED candles only (a candle still forming is never used for a signal):
      ORB          first 5-min close above the 09:15-09:30 high, above VWAP, on higher volume (not chasing)
      VWAP reclaim after >= 3 closes below VWAP, a green candle closes back above VWAP on higher volume
  * For each setup it works out entry, stop, target (2R), quantity (so a stop-out costs <= max_risk_per_trade), and
    whether round-trip costs eat too much of the risk (cost gate). Stale or missing data is rejected, not guessed.
  * A paper engine "takes" fresh BUY setups under hard limits (capital, risk per trade, trades per day, daily loss
    limit, no entries after 14:30, square-off 15:15), manages stop / target / break-even on 1-minute candles, and
    writes every trade to data/journal/intraday_trades_<date>.csv. It is restart-safe (state in a JSON file).

What it does NOT do: place real orders (there is no broker connection), or prove that these rules make money.
Judge the rules on the paper record (scorecard) over 20+ days, net of costs, before risking real money.

Overrides: put any IntradayConfig field in data/intraday_params.json, e.g. {"capital": 20000, "max_risk_per_trade": 150}
(times as "HH:MM").
"""
from __future__ import annotations

import json
import logging
import math
import time as _time
from dataclasses import dataclass, replace
from datetime import datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

from .broker import indian_costs
from .config import IST, MARKET_CLOSE, MARKET_OPEN, Config
from .data import OHLCV, today_bars

log = logging.getLogger(__name__)
BAR = pd.Timedelta(minutes=5)
AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
STATUS_ORDER = {"BUY": 0, "ENTERED": 1, "BLOCKED": 2, "WATCH": 3, "MISSED": 4, "SKIP": 5, "STALE": 6, "WAIT": 7}
SHOWN = ("BUY", "ENTERED", "BLOCKED", "WATCH", "MISSED")


@dataclass
class IntradayConfig:
    capital: float = 10_000.0           # Rs available (no leverage assumed)
    max_risk_per_trade: float = 100.0   # Rs lost if the stop is hit (before charges)
    daily_loss_limit: float = 200.0     # Rs; reaching it flattens everything and halts for the day
    max_trades_per_day: int = 2
    or_minutes: int = 15                # opening range 09:15-09:30
    first_entry: time = time(9, 30)
    last_entry: time = time(14, 30)
    square_off: time = time(15, 15)
    max_risk_pct: float = 1.5           # reject if the stop is further than this % below entry
    breakout_vol_mult: float = 1.2      # breakout candle volume vs average of the previous 6 candles
    max_extension_pct: float = 0.6      # do not chase: price more than this % above the breakout level
    target_r: float = 2.0
    breakeven_at_r: float = 1.0         # after +1R, move the stop to entry
    slippage_bps: float = 5.0           # per side
    max_cost_r: float = 0.25            # skip if round-trip costs exceed this fraction of the risk
    min_dip_bars: int = 3               # VWAP reclaim: closes below VWAP before the reclaim candle
    max_stale_min: int = 12             # latest candle older than this -> data rejected
    fresh_bars: int = 2                 # a signal is actionable only within this many candles of forming
    min_rvol: float = 1.2               # candidate filter (dashboard relative volume)
    max_candidates: int = 40
    fill_mode: str = "signal_close"     # "signal_close": never fill below the signal candle's close; "live": live price
    frozen_min: float = 5.0             # price AND volume unchanged this long -> quote treated as frozen/stale
    rules_version: str = "2"            # tagged on every journal row ("1" = before realistic fills)

    @property
    def max_position_value(self) -> float:
        return self.capital / max(1, self.max_trades_per_day)

    @classmethod
    def load(cls, data_dir) -> "IntradayConfig":
        base = cls()
        p = Path(data_dir) / "intraday_params.json"
        if not p.exists():
            return base
        try:
            raw = json.loads(p.read_text())
            kw = {}
            for k, v in raw.items():
                if not hasattr(base, k) or isinstance(getattr(cls, k, None), property):
                    continue
                cur = getattr(base, k)
                if isinstance(cur, time):
                    h, m = str(v).split(":")
                    kw[k] = time(int(h), int(m))
                else:
                    kw[k] = type(cur)(v)
            return replace(base, **kw)
        except Exception as exc:
            log.warning("ignoring bad %s: %s", p, exc)
            return base


# --------------------------------------------------------------------------- candles
def _session_start(day) -> pd.Timestamp:
    return pd.Timestamp(datetime.combine(day, MARKET_OPEN)).tz_localize(IST)


def to_5m(raw: pd.DataFrame | None, day) -> pd.DataFrame:
    """Today's candles resampled to 5 minutes aligned to 09:15 (works for 1m or 5m input)."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=OHLCV)
    d = raw[np.array(raw.index.date) == day]
    if d.empty:
        return pd.DataFrame(columns=OHLCV)
    out = d[OHLCV].resample("5min", origin=_session_start(day)).agg(AGG)
    return out.dropna(subset=["Close"])


def with_vwap(done: pd.DataFrame) -> pd.DataFrame:
    d = done.copy()
    tp = (d["High"] + d["Low"] + d["Close"]) / 3
    cv = d["Volume"].cumsum().replace(0, np.nan)
    d["vwap"] = (tp * d["Volume"]).cumsum() / cv
    d["vwap"] = d["vwap"].ffill().fillna(d["Close"])
    return d


def _prior_avg_vol(done: pd.DataFrame, i: int) -> float:
    prior = done["Volume"].iloc[max(0, i - 6):i]
    return float(prior.mean()) if len(prior) else float("nan")


# --------------------------------------------------------------------------- sizing + cost gate
def plan_long(price: float, stops: list[float], icfg: IntradayConfig, position_cap: float, risk_budget: float,
              ref_price: float | None = None):
    """Entry/stop/target/qty for a long, or a string saying why not. `stops` are tried in order (tightest sensible
    first is NOT assumed: the first one within max_risk_pct wins)."""
    slip = icfg.slippage_bps / 1e4
    base = max(price, ref_price) if ref_price else price     # a breakout is never bought below its signal close
    entry = base * (1 + slip)
    stop, risk_pct = None, float("nan")
    for s in stops:
        if not (s and s < entry):
            continue
        risk_pct = (entry - s) / entry * 100
        if risk_pct <= icfg.max_risk_pct:
            stop = s
            break
    if stop is None:
        return (f"stop too far ({risk_pct:.1f}% > {icfg.max_risk_pct:.1f}%)" if risk_pct == risk_pct
                else "no valid stop below entry")
    risk_ps = entry - stop * (1 - slip)            # loss per share if stopped out, incl. exit slippage
    qty = int(min(risk_budget // risk_ps, position_cap // entry))
    if qty < 1:
        return "risk budget / capital too small for one share" if risk_budget < risk_ps else "price too high for capital cap"
    risk_rs = qty * risk_ps
    charges = indian_costs(entry * qty, entry * qty) + qty * entry * slip     # statutory charges + exit slippage
    cost_r = charges / risk_rs
    if cost_r > icfg.max_cost_r:
        return f"costs too high ({cost_r:.2f}R > {icfg.max_cost_r:.2f}R)"
    return {"entry": entry, "stop": stop, "target": entry + icfg.target_r * (entry - stop), "qty": qty,
            "risk_rs": risk_rs, "cost_rs": charges}


# --------------------------------------------------------------------------- setups
def _orb(done, price, icfg, ctx):
    n_or = icfg.or_minutes // 5
    orb = done.iloc[:n_or]
    or_high, or_low = float(orb["High"].max()), float(orb["Low"].min())
    vwap = float(done["vwap"].iloc[-1])
    info = {"or_high": or_high, "or_low": or_low, "vwap": vwap}
    cand = None
    for i in range(n_or, len(done)):
        r = done.iloc[i]
        avgv = _prior_avg_vol(done, i)
        if r["Close"] > or_high and r["Close"] > r["vwap"] and avgv == avgv and r["Volume"] >= icfg.breakout_vol_mult * avgv:
            cand = i
            break
    last = done.iloc[-1]
    if cand is None:
        if price > or_high:
            return {"state": "watch", "strategy": "ORB", "trigger": or_high, **info,
                    "reason": f"above range but not confirmed: needs a 5-min close above {or_high:.2f} and VWAP "
                              f"{vwap:.2f} on {icfg.breakout_vol_mult:.1f}x volume"}
        if price >= or_high * (1 - 0.01):
            return {"state": "watch", "strategy": "ORB", "trigger": or_high, **info,
                    "reason": f"buy trigger: 5-min close above {or_high:.2f} (and above VWAP {vwap:.2f}) on volume"}
        return {"state": "none", "strategy": "ORB", **info, "reason": "inside / below the opening range"}
    when = done.index[cand].strftime("%H:%M")
    since = len(done) - 1 - cand
    if last["Close"] <= or_high or last["Close"] <= last["vwap"]:
        return {"state": "none", "strategy": "ORB", **info, "bar": when,
                "reason": f"breakout at {when} failed (closed back below range/VWAP)"}
    if since >= icfg.fresh_bars:
        return {"state": "missed", "strategy": "ORB", **info, "bar": when,
                "reason": f"broke out at {when}; too old to enter now"}
    ext = (price / or_high - 1) * 100
    if ext > icfg.max_extension_pct:
        return {"state": "missed", "strategy": "ORB", **info, "bar": when,
                "reason": f"extended {ext:.2f}% above the range - do not chase"}
    ref = float(done["Close"].iloc[cand]) if icfg.fill_mode == "signal_close" else None
    plan = plan_long(price, [or_low, (or_high + or_low) / 2], icfg, ctx["position_cap"], ctx["risk_budget"], ref)
    if isinstance(plan, str):
        return {"state": "reject", "strategy": "ORB", **info, "bar": when, "reason": plan}
    return {"state": "buy", "strategy": "ORB", **info, "bar": when, "trigger": or_high, **plan,
            "reason": f"close above {or_high:.2f} at {when}, above VWAP, volume confirmed"}


def _vwap_reclaim(done, price, icfg, ctx):
    n_or = icfg.or_minutes // 5
    k = icfg.min_dip_bars
    if len(done) < n_or + k + 1:
        return {"state": "none", "strategy": "VWAP", "reason": "not enough candles for a VWAP setup"}
    cand = None
    for i in range(len(done) - 1, n_or + k - 1, -1):
        r = done.iloc[i]
        dip = done.iloc[i - k:i]
        avgv = _prior_avg_vol(done, i)
        if (r["Close"] > r["vwap"] and r["Close"] > r["Open"] and (dip["Close"] < dip["vwap"]).all()
                and avgv == avgv and r["Volume"] >= icfg.breakout_vol_mult * avgv):
            cand = i
            break
    if cand is None:
        return {"state": "none", "strategy": "VWAP", "reason": "no VWAP reclaim"}
    last = done.iloc[-1]
    when = done.index[cand].strftime("%H:%M")
    if last["Close"] <= last["vwap"] or len(done) - 1 - cand >= icfg.fresh_bars:
        return {"state": "missed", "strategy": "VWAP", "bar": when, "reason": f"VWAP reclaim at {when} is stale or failed"}
    if ctx["live_pct"] is not None and ctx["live_pct"] <= 0:
        return {"state": "none", "strategy": "VWAP", "bar": when, "reason": "stock is down on the day"}
    dip_low = float(done["Low"].iloc[cand - k:cand + 1].min())
    ref = float(done["Close"].iloc[cand]) if icfg.fill_mode == "signal_close" else None
    plan = plan_long(price, [dip_low], icfg, ctx["position_cap"], ctx["risk_budget"], ref)
    if isinstance(plan, str):
        return {"state": "reject", "strategy": "VWAP", "bar": when, "reason": plan}
    return {"state": "buy", "strategy": "VWAP", "bar": when, "vwap": float(last["vwap"]), **plan,
            "reason": f"reclaimed VWAP at {when} after {k}+ closes below, volume confirmed"}


_STATE_STATUS = {"buy": "BUY", "watch": "WATCH", "missed": "MISSED", "reject": "SKIP", "none": "SKIP"}
_STATE_RANK = {"buy": 0, "watch": 1, "missed": 2, "reject": 3, "none": 4}


def evaluate_symbol(sym: str, raw: pd.DataFrame | None, now: datetime, icfg: IntradayConfig, ctx: dict) -> dict:
    """One row per symbol: status BUY / WATCH / MISSED / SKIP / STALE / WAIT, with the trade plan for BUY."""
    row = {"symbol": sym, "strategy": "", "status": "SKIP", "reason": "", "price": None, "entry": None, "stop": None,
           "target": None, "qty": 0, "risk_rs": None, "cost_rs": None, "trigger": None, "vwap": None,
           "or_high": None, "or_low": None, "bar": "", "candle_age_min": None, "quote_unchanged_min": None}
    day, ts_now = now.date(), pd.Timestamp(now)
    b = to_5m(raw, day)
    if b.empty:
        row["reason"] = "no 5-min candles yet"
        return row
    row["price"] = float(b["Close"].iloc[-1])
    age = (ts_now - b.index[-1]).total_seconds() / 60
    row["candle_age_min"] = round(age, 1)
    if age > icfg.max_stale_min:
        row.update(status="STALE", reason=f"latest candle is {age:.0f} min old - data not trusted")
        return row
    done = b[b.index + BAR <= ts_now]                 # completed candles only
    n_or = icfg.or_minutes // 5
    if len(done) < n_or or now.time() < icfg.first_entry:
        row.update(status="WAIT", reason="opening range still forming")
        return row
    orb = done.iloc[:n_or]
    if orb.index[0] != _session_start(day) or (orb.index[-1] - orb.index[0]) != BAR * (n_or - 1):
        row["reason"] = "opening candles missing - cannot define the range"
        return row
    done = with_vwap(done)
    row["vwap"] = float(done["vwap"].iloc[-1])
    if now.time() > icfg.last_entry:
        row["reason"] = f"no new entries after {icfg.last_entry:%H:%M}"
        return row
    results = [_orb(done, row["price"], icfg, ctx), _vwap_reclaim(done, row["price"], icfg, ctx)]
    best = min(results, key=lambda r: _STATE_RANK[r["state"]])
    row["status"] = _STATE_STATUS[best["state"]]
    for k in ("strategy", "reason", "entry", "stop", "target", "qty", "risk_rs", "cost_rs", "trigger", "vwap",
              "or_high", "or_low", "bar"):
        if best.get(k) is not None:
            row[k] = best[k]
    if "or_high" in results[0]:
        row["or_high"], row["or_low"] = results[0]["or_high"], results[0]["or_low"]
    return row


# --------------------------------------------------------------------------- scorecard
def scorecard(journal_dir: Path) -> dict:
    frames = []
    for f in sorted(Path(journal_dir).glob("intraday_trades_*.csv")):
        try:
            frames.append(pd.read_csv(f))
        except Exception:
            continue
    if not frames:
        return {"days": 0, "trades": 0, "verdict": "No paper trades recorded yet."}
    df = pd.concat(frames, ignore_index=True)
    wins, losses = df[df["pnl"] > 0]["pnl"].sum(), -df[df["pnl"] < 0]["pnl"].sum()
    days = int(df["exit_time"].astype(str).str[:10].nunique())
    out = {"days": days, "trades": int(len(df)), "net_pnl": round(float(df["pnl"].sum()), 2),
           "win_rate_pct": round(float((df["pnl"] > 0).mean() * 100), 1),
           "avg_r": round(float(df["r_multiple"].mean()), 2),
           "profit_factor": round(float(wins / losses), 2) if losses > 0 else None}
    if days < 20:
        out["verdict"] = f"Only {days} paper day(s): far too early to judge. Aim for 20+ days with positive net P&L."
    elif out["net_pnl"] <= 0 or out["avg_r"] <= 0:
        out["verdict"] = "No edge so far after costs. Do not trade these rules with real money."
    else:
        out["verdict"] = "Positive so far, but confirm it is not a few lucky trades before risking real money."
    return out


# --------------------------------------------------------------------------- desk
def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return None if math.isnan(f) or math.isinf(f) else round(f, 2)


def _append_rows(path: Path, df: pd.DataFrame) -> None:
    """Append rows to a CSV; if the file exists with different columns (older version) rewrite it with the union."""
    if path.exists():
        try:
            old = pd.read_csv(path)
        except Exception:
            old = None
        if old is not None and list(old.columns) != list(df.columns):
            cols = list(df.columns) + [c for c in old.columns if c not in df.columns]
            pd.concat([old, df], ignore_index=True).reindex(columns=cols).to_csv(path, index=False)
            return
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def quality_score(row: dict, icfg: IntradayConfig) -> float:
    """SHADOW-ONLY ranking of valid setups (never used to pick trades): relative volume, tight stop, strength.
    An unvalidated guess - the shadow log exists so it can be compared with what was actually taken."""
    entry, stop = row.get("entry"), row.get("stop")
    risk_pct = (entry - stop) / entry * 100 if entry and stop else icfg.max_risk_pct
    rv = min(float(row.get("rvol") or 0), 5.0) / 5.0
    tight = max(0.0, 1 - risk_pct / icfg.max_risk_pct)
    strength = min(max(float(row.get("live_pct") or 0), 0.0), 10.0) / 10.0
    return round(0.5 * rv + 0.3 * tight + 0.2 * strength, 3)


DISCOVERY_COLS = ["time", "symbol", "status", "strategy", "signal_bar", "signal_close_time", "lag_min", "price",
                  "candle_age_min", "live_pct", "rvol", "trigger", "reason"]
SHADOW_COLS = ["time", "symbol", "strategy", "signal_bar", "entry", "stop", "target", "qty", "risk_rs", "risk_pct",
               "rvol", "live_pct", "score", "rank_in_cycle", "slots_left", "result"]
SETUP_CSV_COLS = [("symbol", "Symbol"), ("strategy", "Strategy"), ("status", "Status"), ("price", "Price"),
                  ("entry", "Entry"), ("stop", "Stop"), ("target", "Target"), ("qty", "Qty"),
                  ("risk_rs", "Max loss Rs"), ("cost_rs", "Costs Rs"), ("or_high", "Range high"),
                  ("or_low", "Range low"), ("vwap", "VWAP"), ("rvol", "Rel volume"), ("live_pct", "Day % vs prev close"),
                  ("candle_age_min", "Candle age min"), ("quote_unchanged_min", "Quote unchanged min"),
                  ("reason", "Why")]


class IntradayDesk:
    JOURNAL_COLS = ["symbol", "strategy", "qty", "entry", "exit", "stop", "target", "entry_time", "exit_time",
                    "reason", "planned_risk", "charges", "pnl", "r_multiple", "rules_version"]

    def __init__(self, cfg: Config, provider, icfg: IntradayConfig | None = None):
        self.cfg, self.provider = cfg, provider
        self.icfg = icfg or IntradayConfig.load(cfg.data_dir)
        self.day = None
        self._reset()
        self._last_run = 0.0
        self._quotes: dict[str, tuple] = {}
        self.payload: dict = {"status": "idle", "setups": [], "positions": [], "closed": []}

    # ---- state
    def _reset(self):
        self.positions: dict[str, dict] = {}
        self.closed: list[dict] = []
        self.taken: set[str] = set()
        self.trades_taken = 0
        self.realized = 0.0
        self.halted = False
        self.halt_reason = ""
        self.marks: dict[str, float] = {}
        self.blocked: list[dict] = []
        self._seen_status: set[tuple] = set()
        self._shadow_seen: set[tuple] = set()

    def _state_path(self, day) -> Path:
        return self.cfg.journal_dir / f"intraday_state_{day}.json"

    def _journal_path(self, day) -> Path:
        return self.cfg.journal_dir / f"intraday_trades_{day}.csv"

    def _log_path(self, kind: str, day) -> Path:
        return self.cfg.journal_dir / f"intraday_{kind}_{day}.csv"

    def _log(self, kind: str, cols: list[str], rows: list[dict]) -> None:
        if not rows:
            return
        try:
            self.cfg.ensure_dirs()
            _append_rows(self._log_path(kind, self.day), pd.DataFrame(rows).reindex(columns=cols))
        except Exception as exc:                      # logging must never break trading
            log.warning("could not write %s log: %s", kind, exc)

    def _save(self):
        self.cfg.ensure_dirs()
        self._state_path(self.day).write_text(json.dumps({
            "positions": self.positions, "closed": self.closed, "taken": sorted(self.taken),
            "trades_taken": self.trades_taken, "realized": self.realized, "halted": self.halted,
            "halt_reason": self.halt_reason, "blocked": self.blocked}))

    def _load(self, day):
        self.day = day
        self._reset()
        p = self._state_path(day)
        if p.exists():
            try:
                s = json.loads(p.read_text())
                self.positions, self.closed = s["positions"], s["closed"]
                self.taken, self.trades_taken = set(s["taken"]), s["trades_taken"]
                self.realized, self.halted, self.halt_reason = s["realized"], s["halted"], s["halt_reason"]
                self.blocked = s.get("blocked", [])
            except Exception as exc:
                log.warning("could not restore intraday state: %s", exc)
                self._reset()
        for kind, store, keys in (("discovery", self._seen_status, ("symbol", "status")),
                                  ("shadow", self._shadow_seen, ("symbol", "strategy", "signal_bar"))):
            lp = self._log_path(kind, day)                 # so a restart does not log the same things again
            if lp.exists():
                try:
                    for _, r in pd.read_csv(lp, dtype=str).iterrows():
                        store.add(tuple(str(r.get(k)) for k in keys))
                except Exception:
                    pass

    # ---- money
    def _open_pnl(self, sym: str, p: dict) -> tuple[float, float]:
        """(gross, net) P&L of an open position if closed now. Net includes exit slippage and statutory charges."""
        mark = self.marks.get(sym, p["entry"])
        fill = mark * (1 - self.icfg.slippage_bps / 1e4)
        gross = (mark - p["entry"]) * p["qty"]
        net = (fill - p["entry"]) * p["qty"] - indian_costs(p["entry"] * p["qty"], fill * p["qty"])
        return gross, net

    def unrealized(self) -> float:
        """Open P&L after estimated exit costs."""
        return sum(self._open_pnl(s, p)[1] for s, p in self.positions.items())

    def unrealized_gross(self) -> float:
        return sum(self._open_pnl(s, p)[0] for s, p in self.positions.items())

    def day_net(self) -> float:
        return self.realized + self.unrealized()

    def _invested(self) -> float:
        return sum(p["entry"] * p["qty"] for p in self.positions.values())

    def _ctx(self, live_pct):
        room = self.icfg.daily_loss_limit + self.day_net()
        budget = min(self.icfg.max_risk_per_trade, room)
        cap = min(self.icfg.max_position_value, self.icfg.capital + self.realized - self._invested())
        return {"live_pct": live_pct, "position_cap": max(0.0, cap), "risk_budget": max(0.0, budget)}

    # ---- trading actions
    def _open(self, row: dict, now: datetime):
        self.positions[row["symbol"]] = {
            "symbol": row["symbol"], "strategy": row["strategy"], "qty": int(row["qty"]), "entry": row["entry"],
            "stop": row["stop"], "initial_stop": row["stop"], "target": row["target"], "risk_rs": row["risk_rs"],
            "entry_time": now.isoformat(timespec="seconds"), "be_moved": False,
            "rules_version": self.icfg.rules_version}
        self.taken.add(row["symbol"])
        self.trades_taken += 1
        self.marks[row["symbol"]] = row["price"]

    def _close(self, sym: str, price: float, ts, reason: str):
        pos = self.positions.pop(sym)
        slip = self.icfg.slippage_bps / 1e4
        fill = price * (1 - slip)
        charges = indian_costs(pos["entry"] * pos["qty"], fill * pos["qty"])
        pnl = (fill - pos["entry"]) * pos["qty"] - charges
        ts = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        rec = {"symbol": sym, "strategy": pos["strategy"], "qty": pos["qty"], "entry": round(pos["entry"], 2),
               "exit": round(fill, 2), "stop": round(pos["initial_stop"], 2), "target": round(pos["target"], 2),
               "entry_time": pos["entry_time"], "exit_time": ts.isoformat(timespec="seconds"), "reason": reason,
               "planned_risk": round(pos["risk_rs"], 2), "charges": round(charges, 2), "pnl": round(pnl, 2),
               "r_multiple": round(pnl / pos["risk_rs"], 2) if pos["risk_rs"] else 0.0,
               "rules_version": pos.get("rules_version", "1")}
        self.closed.append(rec)
        self.realized += pnl
        self.marks.pop(sym, None)
        self.cfg.ensure_dirs()
        _append_rows(self._journal_path(self.day), pd.DataFrame([rec])[self.JOURNAL_COLS])

    def _manage(self, bars1: dict, now: datetime):
        for sym, pos in list(self.positions.items()):
            b = today_bars(bars1.get(sym), now.date())
            if b.empty:
                continue
            self.marks[sym] = float(b["Close"].iloc[-1])
            after = b[b.index > pd.Timestamp(pos["entry_time"]).floor("min")]
            for ts, bar in after.iterrows():
                if bar["Low"] <= pos["stop"]:                      # stop wins if both are touched in one candle
                    self._close(sym, min(float(bar["Open"]), pos["stop"]), ts,
                                "breakeven_stop" if pos["be_moved"] else "stop")
                    break
                if bar["High"] >= pos["target"]:
                    self._close(sym, pos["target"], ts, "target")
                    break
                if not pos["be_moved"] and bar["High"] >= pos["entry"] + self.icfg.breakeven_at_r * (
                        pos["entry"] - pos["initial_stop"]):
                    pos["stop"], pos["be_moved"] = max(pos["stop"], pos["entry"]), True

    def _flatten(self, now: datetime, reason: str):
        for sym in list(self.positions):
            self._close(sym, self.marks.get(sym, self.positions[sym]["entry"]), now, reason)

    # ---- main entry point (called once per dashboard cycle)
    def update(self, full: pd.DataFrame, now: datetime, force: bool = False) -> dict:
        if self.day != now.date():
            self._load(now.date())
        t = now.time()
        is_open = now.weekday() < 5 and MARKET_OPEN <= t <= MARKET_CLOSE
        if not is_open:
            self.payload = self._payload(now, [], "closed", [])
            return self.payload
        if not force and _time.monotonic() - self._last_run < 45:
            return self.payload
        self._last_run = _time.monotonic()
        notes: list[str] = []
        setups: list[dict] = []
        try:
            cands = pd.DataFrame()
            if full is not None and len(full):
                c = full[full["liquid"] & (full["rvol_live"] >= self.icfg.min_rvol) & (full["live_pct"] > 0)]
                cands = c.sort_values("live_pct", ascending=False).head(self.icfg.max_candidates)
            held = list(self.positions)
            syms = list(dict.fromkeys(list(cands.index) + held))
            bars5 = self.provider.intraday(syms, "5m") if syms else {}
            if held:
                self._manage(self.provider.intraday(held, "1m"), now)
            # limits that flatten the day
            if not self.halted and self.day_net() <= -self.icfg.daily_loss_limit:
                self.halted, self.halt_reason = True, f"daily loss limit Rs {self.icfg.daily_loss_limit:.0f} reached"
                self._flatten(now, "daily_loss_limit")
            if t >= self.icfg.square_off and self.positions:
                self._flatten(now, "square_off")
            lp = cands["live_pct"].to_dict() if len(cands) else {}
            rv = cands["rvol_live"].to_dict() if len(cands) else {}
            for sym in cands.index:
                row = evaluate_symbol(sym, bars5.get(sym), now, self.icfg, self._ctx(lp.get(sym)))
                row["rvol"] = rv.get(sym)
                row["live_pct"] = lp.get(sym)
                row["quote_unchanged_min"] = self._unchanged_min(sym, bars5.get(sym), now)
                if (row["quote_unchanged_min"] or 0) >= self.icfg.frozen_min and row["status"] in ("BUY", "WATCH"):
                    row["status"] = "STALE"
                    row["reason"] = (f"price and volume unchanged for {row['quote_unchanged_min']:.0f} min - quote may "
                                     f"be frozen, not trusted ({row['reason']})")
                setups.append(row)
            buys = [dict(r) for r in setups if r["status"] == "BUY"]
            slots_left = max(0, self.icfg.max_trades_per_day - self.trades_taken)
            for row in sorted((r for r in setups if r["status"] == "BUY"), key=lambda r: -(r.get("rvol") or 0)):
                block = ("HALTED: " + self.halt_reason if self.halted else
                         "already traded this symbol today" if row["symbol"] in self.taken else
                         f"trade limit ({self.icfg.max_trades_per_day}/day) reached"
                         if self.trades_taken >= self.icfg.max_trades_per_day else "")
                if block:
                    row["status"], row["reason"] = "BLOCKED", f"{block} (setup was valid: {row['reason']})"
                    if row["symbol"] not in self.taken and not any(
                            b["symbol"] == row["symbol"] and b["strategy"] == row["strategy"] for b in self.blocked):
                        self.blocked.append({"symbol": row["symbol"], "strategy": row["strategy"],
                                             "time": now.strftime("%H:%M"), "bar": row.get("bar", ""),
                                             "entry": _num(row.get("entry")), "stop": _num(row.get("stop")),
                                             "target": _num(row.get("target")), "qty": row.get("qty"),
                                             "why": block})
                else:
                    ctx = self._ctx(row.get("live_pct"))                 # sizing may have changed after an entry
                    fresh = evaluate_symbol(row["symbol"], bars5.get(row["symbol"]), now, self.icfg, ctx)
                    if fresh["status"] == "BUY":
                        fresh["rvol"], fresh["live_pct"] = row.get("rvol"), row.get("live_pct")
                        row.clear(); row.update(fresh)
                        self._open(row, now)
                        row["status"] = "ENTERED"
                        row["reason"] += " | paper entry taken"
            self._write_logs(setups, buys, slots_left, now)
            for s in held:                                                # held names with no mark yet
                if s in self.positions and s not in self.marks:
                    r = next((x for x in setups if x["symbol"] == s), None)
                    if r and r.get("price"):
                        self.marks[s] = r["price"]
            self._save()
        except Exception as exc:
            log.exception("intraday desk failed")
            notes.append(f"desk error: {type(exc).__name__}: {exc}")
        self.payload = self._payload(now, setups, "ok", notes)
        return self.payload

    def _unchanged_min(self, sym: str, raw, now: datetime):
        """Minutes for which the latest price AND today's cumulative volume have not changed (None if unknown)."""
        b = to_5m(raw, now.date())
        if b.empty:
            return None
        sig = (round(float(b["Close"].iloc[-1]), 4), float(b["Volume"].sum()))
        prev = self._quotes.get(sym)
        since = prev[1] if prev and prev[0] == sig else now
        self._quotes[sym] = (sig, since)
        return round((now - since).total_seconds() / 60, 1)

    def _write_logs(self, setups: list[dict], buys: list[dict], slots_left: int, now: datetime) -> None:
        """Discovery log (when was each stock / status first seen, and how late versus its signal candle) and the
        shadow ranking log (what a quality ranking would have preferred over first-come-first-served)."""
        stamp = now.strftime("%H:%M:%S")
        disc = []
        for r in setups:
            key = (r["symbol"], r["status"])
            if key in self._seen_status:
                continue
            self._seen_status.add(key)
            lag, sig_close = None, ""
            if r.get("bar"):
                try:
                    h, m = map(int, str(r["bar"]).split(":"))
                    sc = datetime.combine(now.date(), time(h, m), tzinfo=IST) + BAR
                    sig_close, lag = sc.strftime("%H:%M"), round((now - sc).total_seconds() / 60, 1)
                except ValueError:
                    pass
            disc.append({"time": stamp, "symbol": r["symbol"], "status": r["status"], "strategy": r.get("strategy"),
                         "signal_bar": r.get("bar"), "signal_close_time": sig_close, "lag_min": lag,
                         "price": _num(r.get("price")), "candle_age_min": r.get("candle_age_min"),
                         "live_pct": _num(r.get("live_pct")), "rvol": _num(r.get("rvol")),
                         "trigger": _num(r.get("trigger")), "reason": r.get("reason")})
        self._log("discovery", DISCOVERY_COLS, disc)

        if buys:
            result = {r["symbol"]: r["status"] for r in setups}
            ranked = sorted(buys, key=lambda r: -quality_score(r, self.icfg))
            sh = []
            for rank, r in enumerate(ranked, 1):
                key = (r["symbol"], r["strategy"], str(r.get("bar")))
                if key in self._shadow_seen:
                    continue
                self._shadow_seen.add(key)
                rp = (r["entry"] - r["stop"]) / r["entry"] * 100
                sh.append({"time": stamp, "symbol": r["symbol"], "strategy": r["strategy"], "signal_bar": r.get("bar"),
                           "entry": _num(r["entry"]), "stop": _num(r["stop"]), "target": _num(r["target"]),
                           "qty": r["qty"], "risk_rs": _num(r["risk_rs"]), "risk_pct": round(rp, 2),
                           "rvol": _num(r.get("rvol")), "live_pct": _num(r.get("live_pct")),
                           "score": quality_score(r, self.icfg), "rank_in_cycle": rank, "slots_left": slots_left,
                           "result": result.get(r["symbol"], "")})
            self._log("shadow", SHADOW_COLS, sh)

    def setups_csv(self) -> str:
        rows = self.payload.get("setups") or []
        out = pd.DataFrame(rows).reindex(columns=[k for k, _ in SETUP_CSV_COLS])
        out.columns = [h for _, h in SETUP_CSV_COLS]
        return out.to_csv(index=False)

    def _payload(self, now, setups, status, notes) -> dict:
        rows = sorted(setups, key=lambda r: (STATUS_ORDER.get(r["status"], 9), -(r.get("rvol") or 0)))
        keep = rows                                                    # everything evaluated, nothing hidden
        positions = []
        for s, p in self.positions.items():
            m = self.marks.get(s, p["entry"])
            gross, net = self._open_pnl(s, p)
            positions.append({**{k: _num(v) if isinstance(v, float) else v for k, v in p.items()},
                              "now": _num(m), "unrealized": _num(net), "unrealized_gross": _num(gross)})
        i = self.icfg
        return {"status": status, "asof": now.strftime("%H:%M:%S"), "mode": "PAPER",
                "limits": {"capital": i.capital, "max_risk_per_trade": i.max_risk_per_trade,
                           "daily_loss_limit": i.daily_loss_limit, "max_trades_per_day": i.max_trades_per_day,
                           "last_entry": i.last_entry.strftime("%H:%M"), "square_off": i.square_off.strftime("%H:%M")},
                "day": {"realized": _num(self.realized), "unrealized": _num(self.unrealized()),
                        "unrealized_gross": _num(self.unrealized_gross()), "net": _num(self.day_net()), "trades_taken": self.trades_taken, "halted": self.halted,
                        "halt_reason": self.halt_reason},
                "setups": [{k: (_num(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                           for r in keep],
                "positions": positions, "closed": self.closed, "blocked": self.blocked, "notes": notes,
                "rules_version": i.rules_version,
                "scorecard": scorecard(self.cfg.journal_dir)}

    def journal_csv(self) -> str:
        frames = []
        for f in sorted(self.cfg.journal_dir.glob("intraday_trades_*.csv")):
            try:
                frames.append(pd.read_csv(f))
            except Exception:
                continue
        return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=self.JOURNAL_COLS)).to_csv(index=False)
