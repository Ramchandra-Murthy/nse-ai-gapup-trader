"""The REAL risk policy (Rs 10,000 capital, Rs 100 max risk incl. costs and slippage, 2 trades/day, no shorts)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trader_agent import risk_policy as rp
from trader_agent.core import paper_trading as pt


def times(n):
    out, h, m = [], 9, 15
    for _ in range(n):
        out.append(f"{h:02d}:{m:02d}")
        m += 5
        if m >= 60:
            h, m = h + 1, m - 60
    return out


def day(rest, date="2026-12-11", base=200.0):
    """3 opening-range candles (high base+1, low base-1) followed by `rest` = [(o,h,l,c)] candles."""
    orc = [(base, base + 1, base - 0.5, base), (base, base + 1, base - 1, base + 0.5), (base + 0.5, base + 1, base - 0.5, base)]
    t = times(3 + len(rest))
    return [dict(date=date, time=t[i], open=o, high=h, low=l, close=c, volume=1000.0)
            for i, (o, h, l, c) in enumerate(orc + rest)]


LONG_THEN = [(200.5, 202.5, 200.5, 202.2)]          # closes above OR high 201 -> long signal, enters next open


class Policy(unittest.TestCase):
    def test_defaults_are_the_users_constraints(self):
        p = rp.RiskPolicy()
        self.assertEqual((p.capital, p.max_risk_per_trade, p.max_trades_per_day, p.max_leverage, p.allow_short),
                         (10000.0, 100.0, 2, 1.0, False))
        self.assertEqual(rp.POLICY, p)

    def test_sizing_never_exceeds_risk_or_capital(self):
        p = rp.RiskPolicy()
        for entry in (20, 87.5, 200, 733.3, 1500, 4800, 9000):
            for rps in (0.2, 0.9, 2.0, 6.5, 40, 150):
                q = rp.size_position(entry, rps, p)
                self.assertLessEqual(rp.worst_case_loss(q, entry, rps, p), p.max_risk_per_trade + 1e-9)
                self.assertLessEqual(q * entry, p.capital + 1e-9)

    def test_stock_too_expensive_gets_zero_shares(self):
        self.assertEqual(rp.size_position(12000, 50, rp.RiskPolicy()), 0)

    def test_negative_or_zero_policy_rejected(self):
        with self.assertRaises(ValueError):
            rp.RiskPolicy(capital=-1).validate()
        with self.assertRaises(ValueError):
            rp.RiskPolicy(max_trades_per_day=0).validate()

    def test_policy_file_can_only_be_set_by_human_and_is_validated(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "risk_policy.json"
            f.write_text(json.dumps({"capital": 20000, "max_risk_per_trade": 150, "bogus": 1}))
            p = rp.load_policy(f)
            self.assertEqual((p.capital, p.max_risk_per_trade, p.allow_short), (20000, 150, False))
            f.write_text("{not json")
            with self.assertRaises(ValueError):
                rp.load_policy(f)


class Simulator(unittest.TestCase):
    def test_stop_out_loss_within_max_risk_including_costs_and_slippage(self):
        d = day(LONG_THEN + [(202, 202.2, 198, 198.5)])            # entry ~202, then falls through the stop at 199
        t = pt.simulate_day("AAA", d, pt.Config())
        self.assertEqual(t["side"], "LONG")
        self.assertEqual(t["exit_reason"], "stop")
        self.assertGreaterEqual(t["net_pnl"], -100.0)
        self.assertLess(t["net_pnl"], -60.0)                        # it really is sized near the Rs 100 budget
        self.assertLessEqual(t["qty"] * t["entry"], 10000.0)

    def test_gap_through_stop_fills_at_open_and_can_exceed_budget(self):
        d = day(LONG_THEN + [(202, 202.2, 202, 202), (195, 196, 194, 195)])   # next candle OPENS far below the stop
        t = pt.simulate_day("AAA", d, pt.Config())
        self.assertEqual(t["exit_reason"], "stop")
        self.assertLess(t["exit"], 199.0)                           # filled near the open (195), not at the stop (199)
        self.assertLess(t["net_pnl"], -100.0)                       # honest: sizing is not a guarantee

    def test_shorts_are_disabled(self):
        d = day([(199.5, 199.6, 197.5, 197.8), (198, 198, 197, 197.5), (197.5, 198, 190, 191)])
        self.assertIsNone(pt.simulate_day("AAA", d, pt.Config()))

    def test_config_cannot_loosen_the_policy(self):
        loose = pt.Config(capital=1e9, risk_pct=100.0, max_risk=1e6, max_trades_per_day=50, max_leverage=10,
                          allow_short=True, cost_pct=0.0, slippage_pct=0.0, max_stop_pct=50)
        eff = pt._effective(loose)
        self.assertEqual(eff, rp.POLICY)
        d = day(LONG_THEN + [(202, 202.2, 198, 198.5)])
        self.assertGreaterEqual(pt.simulate_day("AAA", d, loose)["net_pnl"], -100.0)

    def test_config_can_tighten(self):
        eff = pt._effective(pt.Config(max_risk=50.0, max_trades_per_day=1))
        self.assertEqual((eff.max_risk_per_trade, eff.max_trades_per_day), (50.0, 1))


class DayLimits(unittest.TestCase):
    def trade(self, sym, entry_time, exit_time, entry=100.0, qty=50):
        return {"date": "2026-12-11", "symbol": sym, "side": "LONG", "entry_time": entry_time, "entry": entry,
                "qty": qty, "exit_time": exit_time, "gross_pnl": 100.0, "costs": 10.0, "net_pnl": 90.0,
                "r_multiple": 1.0}

    def test_max_two_trades_per_day_across_symbols_earliest_first(self):
        trades = [self.trade("D", "11:00", "11:30", qty=10), self.trade("A", "09:40", "09:50", qty=10),
                  self.trade("C", "10:30", "10:40", qty=10), self.trade("B", "09:55", "10:05", qty=10)]
        acc, rej = rp.select_day_trades(trades, rp.RiskPolicy())
        self.assertEqual([t["symbol"] for t in acc], ["A", "B"])   # chosen by trigger time, not by outcome
        self.assertEqual(len(rej), 2)

    def test_capital_is_shared_while_a_trade_is_open(self):
        a = self.trade("A", "09:40", "13:00", entry=100.0, qty=80)       # 8,000 deployed
        b = self.trade("B", "10:00", "11:00", entry=100.0, qty=60)       # wants 6,000, only 2,000 free
        acc, _ = rp.select_day_trades([a, b], rp.RiskPolicy())
        self.assertEqual([t["qty"] for t in acc], [80, 20])
        self.assertAlmostEqual(acc[1]["net_pnl"], 90.0 * 20 / 60, places=2)   # P&L scales with size
        self.assertEqual(acc[1]["r_multiple"], 1.0)

    def test_capital_is_free_again_after_exit(self):
        a = self.trade("A", "09:40", "09:50", entry=100.0, qty=100)
        b = self.trade("B", "10:00", "11:00", entry=100.0, qty=100)
        acc, _ = rp.select_day_trades([a, b], rp.RiskPolicy())
        self.assertEqual([t["qty"] for t in acc], [100, 100])

    def test_apply_day_limits_groups_by_date(self):
        t1 = [dict(self.trade(s, f"09:{40 + i}", "10:00", qty=5)) for i, s in enumerate("ABC")]
        t2 = [dict(self.trade(s, f"09:{40 + i}", "10:00", qty=5), date="2026-12-12") for i, s in enumerate("ABC")]
        acc, rej = pt.apply_day_limits(t1 + t2, pt.Config())
        self.assertEqual(len(acc), 4)
        self.assertEqual(len(rej), 2)


if __name__ == "__main__":
    unittest.main()
