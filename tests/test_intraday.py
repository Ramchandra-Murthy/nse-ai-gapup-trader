"""Day-trade desk tests (hand-built candles, no network):  python -m unittest tests.test_intraday -v"""
import sys
import tempfile
import unittest
from datetime import date, datetime, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from nse_ai_trader.config import IST, Config
from nse_ai_trader.intraday import (IntradayConfig, IntradayDesk, _append_rows, evaluate_symbol, plan_long, scorecard,
                                    to_5m)

DAY = date(2026, 12, 10)  # a Thursday
COLS = ["Open", "High", "Low", "Close", "Volume"]


def at(h, m):
    return datetime.combine(DAY, time(h, m), tzinfo=IST)


def candles(rows, step=5, start=(9, 15)):
    idx = pd.date_range(at(*start), periods=len(rows), freq=f"{step}min")
    return pd.DataFrame(rows, columns=COLS, index=idx)


OR = [(100.0, 100.5, 99.8, 100.2, 10000), (100.2, 100.4, 99.9, 100.1, 10000), (100.1, 100.5, 99.9, 100.3, 10000)]
ORB_UP = OR + [(100.3, 101.0, 100.3, 100.8, 20000)]                # 09:30 candle closes above the 100.50 range high
CTX = {"live_pct": 2.0, "position_cap": 5000.0, "risk_budget": 100.0}
ICFG = IntradayConfig()


class FakeProv:
    name = "fake"

    def __init__(self, b5=None, b1=None):
        self.b5, self.b1 = b5 or {}, b1 or {}

    def intraday(self, symbols, interval="1m"):
        src = self.b5 if interval == "5m" else self.b1
        return {s: src[s] for s in symbols if s in src}


class T(unittest.TestCase):
    # ------------------------------------------------------------- candles / signals
    def test_resample_1m_to_5m(self):
        one = candles([(100 + i * 0.1, 100.2 + i * 0.1, 99.9 + i * 0.1, 100.1 + i * 0.1, 100) for i in range(15)], step=1)
        five = to_5m(one, DAY)
        self.assertEqual(len(five), 3)
        self.assertEqual(float(five["Volume"].iloc[0]), 500.0)
        self.assertEqual(float(five["Open"].iloc[0]), 100.0)

    def test_orb_buy_with_sizing_and_cost_gate(self):
        raw = candles(ORB_UP + [(100.8, 100.9, 100.7, 100.9, 3000)])    # 09:35 candle still forming at 09:36
        r = evaluate_symbol("AAA.NS", raw, at(9, 36), ICFG, CTX)
        self.assertEqual(r["status"], "BUY", r["reason"])
        self.assertEqual(r["strategy"], "ORB")
        self.assertLess(r["stop"], r["entry"]); self.assertGreater(r["target"], r["entry"])
        self.assertLessEqual(r["risk_rs"], 100.0)                       # a stop-out costs at most Rs 100
        self.assertLessEqual(r["qty"] * r["entry"], 5000.0)             # capital cap per trade
        self.assertAlmostEqual((r["target"] - r["entry"]) / (r["entry"] - r["stop"]), 2.0, places=2)

    def test_forming_candle_never_triggers(self):
        raw = candles(OR + [(100.3, 101.0, 100.3, 100.8, 20000)])       # breakout candle ends 09:35, now 09:32
        r = evaluate_symbol("AAA.NS", raw, at(9, 32), ICFG, CTX)
        self.assertNotEqual(r["status"], "BUY")
        self.assertEqual(r["status"], "WATCH")

    def test_stale_data_rejected(self):
        raw = candles(ORB_UP)                                            # last candle starts 09:30
        r = evaluate_symbol("AAA.NS", raw, at(9, 55), ICFG, CTX)
        self.assertEqual(r["status"], "STALE")

    def test_no_chasing_extended_move(self):
        raw = candles(ORB_UP + [(100.8, 101.7, 100.8, 101.6, 5000)])    # price 1.1% above the range high
        r = evaluate_symbol("AAA.NS", raw, at(9, 36), ICFG, CTX)
        self.assertEqual(r["status"], "MISSED")
        self.assertIn("chase", r["reason"])

    def test_old_breakout_is_missed(self):
        raw = candles(ORB_UP + [(100.8, 100.9, 100.7, 100.8, 9000), (100.8, 100.9, 100.7, 100.8, 9000),
                                (100.8, 100.9, 100.7, 100.85, 9000)])
        r = evaluate_symbol("AAA.NS", raw, at(9, 51), ICFG, CTX)         # breakout candle is 3 candles old
        self.assertEqual(r["status"], "MISSED")

    def test_failed_breakout_not_bought(self):
        raw = candles(ORB_UP + [(100.8, 100.8, 100.0, 100.1, 12000)])    # next candle closes back inside the range
        r = evaluate_symbol("AAA.NS", raw, at(9, 41), ICFG, CTX)
        self.assertNotEqual(r["status"], "BUY")

    def test_weak_volume_breakout_not_confirmed(self):
        weak = OR + [(100.3, 101.0, 100.3, 100.8, 9000)]                 # below 1.2x the average volume
        r = evaluate_symbol("AAA.NS", candles(weak), at(9, 36), ICFG, CTX)
        self.assertNotEqual(r["status"], "BUY")

    def test_wide_range_rejected(self):
        wide = [(100.0, 104.0, 98.0, 103.0, 10000)] * 3 + [(103.0, 104.5, 103.0, 104.3, 20000)]
        r = evaluate_symbol("AAA.NS", candles(wide), at(9, 36), ICFG, CTX)
        self.assertNotEqual(r["status"], "BUY")
        self.assertIn("stop too far", r["reason"])

    def test_vwap_reclaim_buy(self):
        rows = OR + [(100.1, 100.2, 99.7, 99.8, 9000), (99.8, 99.9, 99.5, 99.6, 9000), (99.6, 99.7, 99.4, 99.5, 9000),
                     (99.5, 99.6, 99.3, 99.4, 9000), (99.4, 100.2, 99.4, 100.1, 22000)]
        r = evaluate_symbol("AAA.NS", candles(rows), at(10, 1), ICFG, CTX)
        self.assertEqual(r["status"], "BUY", r["reason"])
        self.assertEqual(r["strategy"], "VWAP")
        self.assertLess(r["stop"], r["entry"])

    def test_no_new_entries_late_in_the_day(self):
        raw = candles(ORB_UP + [(100.8, 100.9, 100.7, 100.9, 3000)])
        r = evaluate_symbol("AAA.NS", raw, at(14, 40), ICFG, CTX)        # stale anyway; also past last entry
        self.assertNotEqual(r["status"], "BUY")

    def test_plan_long_limits(self):
        self.assertIn("costs too high", plan_long(250.0, [249.0], ICFG, 5000.0, 100.0))   # 0.4% stop: costs eat 0.3R
        p = plan_long(250.0, [247.0], ICFG, 5000.0, 100.0)                                 # 1.2% stop is workable
        self.assertIsInstance(p, dict)
        self.assertLessEqual(p["risk_rs"], 100.0); self.assertLessEqual(p["qty"] * p["entry"], 5000.0)
        self.assertIsInstance(plan_long(20000.0, [19900.0], ICFG, 5000.0, 100.0), str)   # one share costs too much
        self.assertIsInstance(plan_long(100.0, [90.0], ICFG, 5000.0, 100.0), str)         # stop 10% away
        self.assertIsInstance(plan_long(100.0, [99.95], ICFG, 5000.0, 100.0), str)        # costs swallow a 0.05% stop

    # ------------------------------------------------------------- paper engine
    def _desk(self, b5, b1=None, **kw):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        cfg = Config(data_dir=Path(self.tmp.name))
        cfg.ensure_dirs()
        desk = IntradayDesk(cfg, FakeProv(b5, b1), IntradayConfig(**kw))
        return cfg, desk

    @staticmethod
    def _full(*syms):
        return pd.DataFrame({"liquid": True, "rvol_live": 3.0, "live_pct": 2.0}, index=list(syms))

    def _setup_bars(self, *syms):
        raw = candles(ORB_UP + [(100.8, 100.9, 100.7, 100.9, 3000)])
        return {s: raw for s in syms}

    def test_paper_entry_then_stop_loss_is_capped(self):
        b1 = {"AAA.NS": candles([(100.9, 100.95, 99.0, 99.2, 500)], step=1, start=(9, 38))}   # drops through the stop
        cfg, desk = self._desk(self._setup_bars("AAA.NS"), b1)
        out = desk.update(self._full("AAA.NS"), at(9, 36), force=True)
        self.assertEqual(len(desk.positions), 1, out["setups"])
        planned = desk.positions["AAA.NS"]["risk_rs"]
        desk.update(self._full("AAA.NS"), at(9, 40), force=True)
        self.assertEqual(len(desk.closed), 1)
        rec = desk.closed[0]
        self.assertEqual(rec["reason"], "stop")
        self.assertLess(rec["pnl"], 0)
        self.assertGreaterEqual(rec["pnl"], -(planned + rec["charges"] + 1.0))       # loss ~ planned risk + charges
        self.assertTrue((cfg.journal_dir / f"intraday_trades_{DAY}.csv").exists())

    def test_target_hit_books_profit(self):
        b1 = {"AAA.NS": candles([(100.9, 103.5, 100.9, 103.4, 500)], step=1, start=(9, 38))}
        _, desk = self._desk(self._setup_bars("AAA.NS"), b1)
        desk.update(self._full("AAA.NS"), at(9, 36), force=True)
        desk.update(self._full("AAA.NS"), at(9, 40), force=True)
        self.assertEqual(desk.closed[0]["reason"], "target")
        self.assertGreater(desk.closed[0]["pnl"], 0)

    def test_max_trades_and_no_reentry(self):
        b1 = {s: candles([(100.9, 100.95, 99.0, 99.2, 500)], step=1, start=(9, 38)) for s in ("A.NS", "B.NS", "C.NS")}
        _, desk = self._desk(self._setup_bars("A.NS", "B.NS", "C.NS"), b1)
        out = desk.update(self._full("A.NS", "B.NS", "C.NS"), at(9, 36), force=True)
        self.assertEqual(desk.trades_taken, 2)                                          # 2 trades per day, not 3
        self.assertEqual(sum(r["status"] == "BLOCKED" for r in out["setups"]), 1)
        desk.update(self._full("A.NS", "B.NS", "C.NS"), at(9, 45), force=True)          # both stopped out
        out = desk.update(self._full("A.NS", "B.NS", "C.NS"), at(9, 46), force=True)
        self.assertEqual(desk.trades_taken, 2)
        self.assertEqual(len(desk.positions), 0)                                        # nothing re-entered

    def test_daily_loss_limit_halts_and_flattens(self):
        b1 = {s: candles([(100.9, 100.95, 99.0, 99.2, 500)], step=1, start=(9, 38)) for s in ("A.NS", "B.NS")}
        _, desk = self._desk(self._setup_bars("A.NS", "B.NS"), b1, daily_loss_limit=50.0, max_risk_per_trade=100.0)
        desk.update(self._full("A.NS", "B.NS"), at(9, 36), force=True)
        for pos in desk.positions.values():
            self.assertLessEqual(pos["risk_rs"], 50.0 + 1e-6)                           # sized to the remaining loss room
        out = desk.update(self._full("A.NS", "B.NS"), at(9, 45), force=True)
        self.assertLessEqual(desk.day_net(), -50.0 + 15)                                # realised loss roughly the limit
        out = desk.update(self._full("A.NS", "B.NS"), at(9, 50), force=True)
        self.assertTrue(desk.halted)
        self.assertEqual(len(desk.positions), 0)

    def test_square_off_and_restart_restores_state(self):
        cfg, desk = self._desk(self._setup_bars("AAA.NS"), {})
        desk.update(self._full("AAA.NS"), at(9, 36), force=True)
        self.assertEqual(len(desk.positions), 1)
        desk2 = IntradayDesk(cfg, FakeProv(), IntradayConfig())                          # simulate a dashboard restart
        desk2.update(self._full(), at(9, 50), force=True)
        self.assertEqual(list(desk2.positions), ["AAA.NS"])
        self.assertEqual(desk2.trades_taken, 1)
        desk2.update(self._full(), at(15, 16), force=True)
        self.assertEqual(len(desk2.positions), 0)
        self.assertEqual(desk2.closed[0]["reason"], "square_off")

    def test_scorecard_is_honest_about_small_samples(self):
        cfg, desk = self._desk(self._setup_bars("AAA.NS"), {"AAA.NS": candles([(100.9, 103.5, 100.9, 103.4, 500)], step=1, start=(9, 38))})
        desk.update(self._full("AAA.NS"), at(9, 36), force=True)
        desk.update(self._full("AAA.NS"), at(9, 40), force=True)
        sc = scorecard(cfg.journal_dir)
        self.assertEqual(sc["trades"], 1)
        self.assertIn("too early", sc["verdict"])
        self.assertIn("symbol", desk.journal_csv().splitlines()[0])

    def test_closed_market_makes_no_decisions(self):
        _, desk = self._desk(self._setup_bars("AAA.NS"))
        out = desk.update(self._full("AAA.NS"), at(8, 30), force=True)
        self.assertEqual(out["status"], "closed")
        self.assertEqual(desk.trades_taken, 0)

    # ------------------------------------------------------------- v2: realistic fills, net P&L, logs
    def test_fill_never_below_signal_close(self):
        pulled_back = candles(ORB_UP + [(100.8, 100.85, 100.5, 100.55, 3000)])        # forming candle is below the 100.80 signal close
        r = evaluate_symbol("AAA.NS", pulled_back, at(9, 36), ICFG, CTX)
        self.assertEqual(r["status"], "BUY", r["reason"])
        self.assertGreaterEqual(r["entry"], 100.8 * (1 + ICFG.slippage_bps / 1e4) - 1e-9)
        live = evaluate_symbol("AAA.NS", pulled_back, at(9, 36), IntradayConfig(fill_mode="live"), CTX)
        self.assertLess(live["entry"], r["entry"])                                      # old behaviour is still selectable

    def test_open_pnl_is_after_costs_and_journal_is_versioned(self):
        b1 = {"AAA.NS": candles([(100.9, 103.5, 100.9, 103.4, 500)], step=1, start=(9, 38))}
        _, desk = self._desk(self._setup_bars("AAA.NS"), b1)
        out = desk.update(self._full("AAA.NS"), at(9, 36), force=True)
        pos = out["positions"][0]
        self.assertLess(pos["unrealized"], pos["unrealized_gross"])                     # costs + exit slippage deducted
        self.assertAlmostEqual(out["day"]["net"], out["day"]["unrealized"] + out["day"]["realized"], places=1)
        desk.update(self._full("AAA.NS"), at(9, 40), force=True)
        self.assertEqual(desk.closed[0]["rules_version"], "2")

    def test_frozen_quote_is_not_trusted(self):
        flat = candles(OR + [(100.3, 100.45, 100.2, 100.4, 10000)])                     # near the range high: WATCH
        _, desk = self._desk({"AAA.NS": flat}, frozen_min=4.0)
        first = desk.update(self._full("AAA.NS"), at(9, 36), force=True)["setups"][0]
        self.assertEqual(first["status"], "WATCH", first["reason"])
        later = desk.update(self._full("AAA.NS"), at(9, 41), force=True)["setups"][0]   # same price and volume 5 min later
        self.assertEqual(later["status"], "STALE")
        self.assertIn("frozen", later["reason"])

    def test_every_evaluated_stock_is_shown(self):
        down = candles(OR + [(99.0, 99.1, 97.9, 98.0, 5000)])
        syms = [f"S{i:02d}.NS" for i in range(15)]
        _, desk = self._desk({s: down for s in syms})
        out = desk.update(self._full(*syms), at(9, 36), force=True)
        self.assertEqual(len(out["setups"]), 15)                                        # no 10-row cap on SKIP rows

    def test_discovery_shadow_and_blocked_logs_survive_restart(self):
        cfg, desk = self._desk(self._setup_bars("A.NS", "B.NS", "C.NS"), {})
        out = desk.update(self._full("A.NS", "B.NS", "C.NS"), at(9, 36), force=True)
        self.assertEqual(len(out["blocked"]), 1)
        disc = pd.read_csv(cfg.journal_dir / f"intraday_discovery_{DAY}.csv")
        self.assertEqual(set(disc["symbol"]), {"A.NS", "B.NS", "C.NS"})
        self.assertAlmostEqual(float(disc["lag_min"].iloc[0]), 1.0)                     # 09:30 candle closed 09:35, seen 09:36
        shadow = pd.read_csv(cfg.journal_dir / f"intraday_shadow_{DAY}.csv")
        self.assertEqual(len(shadow), 3)
        self.assertEqual(sorted(shadow["result"]), ["BLOCKED", "ENTERED", "ENTERED"])
        self.assertEqual(sorted(shadow["rank_in_cycle"]), [1, 2, 3])
        desk2 = IntradayDesk(cfg, FakeProv(self._setup_bars("A.NS", "B.NS", "C.NS"), {}), IntradayConfig())
        out2 = desk2.update(self._full("A.NS", "B.NS", "C.NS"), at(9, 37), force=True)
        self.assertEqual(len(out2["blocked"]), 1)                                       # blocked list restored, not duplicated
        disc2 = pd.read_csv(cfg.journal_dir / f"intraday_discovery_{DAY}.csv")
        self.assertEqual(int(((disc2["symbol"] == "A.NS") & (disc2["status"] == "ENTERED")).sum()), 1)
        self.assertEqual(len(pd.read_csv(cfg.journal_dir / f"intraday_shadow_{DAY}.csv")), 3)

    def test_journal_with_old_columns_is_migrated_not_corrupted(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        p = Path(tmp.name) / "j.csv"
        pd.DataFrame([{"symbol": "OLD", "pnl": -8.55}]).to_csv(p, index=False)
        _append_rows(p, pd.DataFrame([{"symbol": "NEW", "pnl": 5.0, "rules_version": "2"}]))
        out = pd.read_csv(p)
        self.assertEqual(list(out["symbol"]), ["OLD", "NEW"])
        self.assertIn("rules_version", out.columns)
        self.assertEqual(len(out), 2)

    def test_dashboard_exposes_desk_and_journal(self):
        import json, threading, urllib.request
        from http.server import ThreadingHTTPServer
        from nse_ai_trader.dashboard import DashboardState, _handler
        from nse_ai_trader.data import SyntheticProvider
        from nse_ai_trader.features import build_panel
        from nse_ai_trader.model import GapModel
        syms = [f"STK{i:03d}.NS" for i in range(60)]
        prov = SyntheticProvider(asof=date(2026, 12, 7))
        model = GapModel().fit(build_panel(prov.daily(syms)))
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        cfg = Config(data_dir=Path(tmp.name), min_avg_turnover_cr=0.0, min_price=1.0)
        fixed = datetime.combine(date(2026, 12, 7), time(9, 20), tzinfo=IST)
        st = DashboardState(cfg, prov, model, syms, lambda: fixed, demo=True, refresh=30)
        st.refresh_once()
        snap = st.snapshot()
        self.assertEqual(snap["status"], "ok")
        self.assertIn(snap["intraday"]["status"], ("ok", "closed"))
        self.assertEqual(snap["intraday"]["mode"], "PAPER")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _handler(st))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            body = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/download/journal.csv", timeout=5).read()
            self.assertIn(b"symbol", body)
            json.loads(urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/scan", timeout=5).read())
            desk_csv = urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/download/desk.csv", timeout=5).read()
            self.assertIn(b"Symbol,Strategy,Status", desk_csv)                       # labelled columns
            self.assertIn("quote_age_s", urllib.request.urlopen(
                f"http://127.0.0.1:{srv.server_address[1]}/download/all.csv", timeout=5).read().decode("utf-8-sig"))
        finally:
            srv.shutdown(); srv.server_close()


if __name__ == "__main__":
    unittest.main()
