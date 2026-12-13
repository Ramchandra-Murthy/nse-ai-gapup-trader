"""Offline tests for the ORB+VWAP paper-trading rules, using hand-made candles."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import os, shutil, tempfile
from trader_agent.core import paper_trading as pt
from trader_agent import risk_policy as rp
from trader_agent.core.paper_trading import Config as _Config, simulate_day, compute_stats

# These are RULE tests with round numbers, so use a loose test policy (Rs 1 lakh, Rs 1000 risk, shorts on, zero
# costs). The REAL policy (Rs 10,000 / Rs 100 / 2 trades / no shorts) is tested in tests/test_risk_policy.py.
rp.POLICY = rp.RiskPolicy(capital=100000, max_risk_per_trade=1000, max_trades_per_day=99, allow_short=True,
                          max_stop_pct=5.0, cost_pct=0.0, slippage_pct=0.0)
BIG = dict(capital=100000.0, max_risk=1000.0, max_trades_per_day=99, allow_short=True, max_stop_pct=5.0,
           cost_pct=0.0, slippage_pct=0.0)


def Config(**kw):
    return _Config(**{**BIG, **kw})


def mk(time, o, h, l, c, v=1000, date="2026-12-11"):
    return {"date": date, "time": time, "open": o, "high": h, "low": l, "close": c, "volume": v}


def times(n):
    out, h, m = [], 9, 15
    for _ in range(n):
        out.append(f"{h:02d}:{m:02d}"); m += 5
        if m >= 60: h, m = h + 1, m - 60
    return out

OR = [(100, 101, 99, 100), (100, 101, 99.5, 100.5), (100.5, 101, 99, 100)]  # OR high 101, low 99
cfg = Config(cost_pct=0.0, max_stop_pct=5.0)

def day(rest):
    t = times(3 + len(rest))
    return [mk(t[i], *c) for i, c in enumerate(OR + rest)]

# 1. long breakout, hits target (risk=102-99=3, target=102+4.5=106.5)
d = day([(100, 102.5, 100, 102.2), (102, 103, 101.8, 102.8), (102, 107, 102, 106)])
t = simulate_day("AAA", d, cfg)
assert t and t["side"] == "LONG" and t["exit_reason"] == "target" and t["target"] == 106.5, t
assert t["entry"] == 102.0 and t["qty"] == int(1000 / 3), t

# 2. long breakout, stop hit (stop = OR low 99); same-candle stop+target -> stop wins
d = day([(100, 102.5, 100, 102.2), (102, 107, 98, 100)])
t = simulate_day("AAA", d, cfg)
assert t["exit_reason"] == "stop" and t["net_pnl"] < 0 and t["r_multiple"] == -1.0, t

# 3. short breakdown
d = day([(100, 100, 98, 98.2), (98, 98.5, 97.5, 98), (98, 98, 93, 94)])
t = simulate_day("AAA", d, cfg)
assert t["side"] == "SHORT" and t["exit_reason"] == "target", t
assert simulate_day("AAA", d, Config(allow_short=False, cost_pct=0, max_stop_pct=5.0)) is None

# 4. no breakout -> no trade
assert simulate_day("AAA", day([(100, 100.9, 99.1, 100)] * 5), cfg) is None

# 5. VWAP filter: huge early volume pushes VWAP above a weak breakout close -> no long
d = day([(100, 101.5, 100, 101.2, 10)] * 4)
d[0]["volume"] = d[1]["volume"] = d[2]["volume"] = 100000
for c in d[:3]:
    c["high"], c["low"], c["close"] = 110, 99, 109   # inflates VWAP (~106)
d[0]["high"] = d[1]["high"] = d[2]["high"] = 101.0   # keep OR high at 101 though
assert simulate_day("AAA", d, cfg) is None

# 6. time exit
rest = [(100, 102.5, 100, 102.2)] + [(102, 102.6, 101.5, 102)] * 80
d = day(rest)
t = simulate_day("AAA", d, cfg)
assert t["exit_reason"] == "time_exit" and t["exit_time"] >= "15:15", t

# 7. costs reduce P&L
d = day([(100, 102.5, 100, 102.2), (102, 107, 102, 106)])
assert simulate_day("A", d, Config(cost_pct=0.05))["net_pnl"] < simulate_day("A", d, cfg)["net_pnl"]

# 8. stats + journal dedupe
s = compute_stats([{"date": "2026-12-01", "net_pnl": "100", "r_multiple": "1"},
                   {"date": "2026-12-02", "net_pnl": "-50", "r_multiple": "-1"},
                   {"date": "2026-12-03", "net_pnl": "-20", "r_multiple": "-0.4"}])
assert s["trades"] == 3 and s["total_net_pnl"] == 30 and s["max_drawdown"] == 70 and s["win_rate_pct"] == 33.3, s
tmp = tempfile.mkdtemp(); pt.WORKSPACE = pt.WORKSPACE.__class__(tmp)
import trader_agent.core.builtin_tools as bt
bt.WORKSPACE = pt.WORKSPACE
pt._safe_path = lambda n: pt.WORKSPACE / n
tr = simulate_day("AAA", day([(100, 102.5, 100, 102.2), (102, 107, 102, 106)]), cfg)
assert pt.append_trades([tr]) == 1 and pt.append_trades([tr]) == 0 and len(pt.read_journal()) == 1
pt.fetch_intraday = lambda s, d=None: day([(100, 102.5, 100, 102.2), (102, 107, 102, 106)])
trades, msgs, added = pt.run_session(["BBB"], "2026-12-11", cfg)
assert len(trades) == 1 and added == 1
# 9. backfill: two past days -> trades; today's session is skipped; reruns don't duplicate
from datetime import datetime
base = day([(100, 102.5, 100, 102.2), (102, 107, 102, 106)])
def rng(sym, days=30):
    out = {}
    for d in ("2026-11-02", "2026-11-03", datetime.now().strftime("%Y-%m-%d")):
        out[d] = [dict(c, date=d) for c in base]
    return out
pt.fetch_intraday_range = rng
tr, ms, added = pt.backfill(["CCC"], 30, cfg)
assert len(tr) == 2 and added == 2, (tr, ms, added)
assert pt.backfill(["CCC"], 30, cfg)[2] == 0
shutil.rmtree(tmp)
print("PAPER TRADING TESTS PASSED")
