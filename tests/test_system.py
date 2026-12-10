"""Offline tests using the synthetic provider:  python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from datetime import date, datetime, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from nse_ai_trader.backtest import walk_forward
from nse_ai_trader.broker import PaperBroker, indian_costs
from nse_ai_trader.config import IST, Config
from nse_ai_trader.data import SyntheticProvider
from nse_ai_trader.engine import Engine
from nse_ai_trader.features import FEATURES, build_panel, symbol_features
from nse_ai_trader.model import GapModel
from nse_ai_trader.risk import RiskManager
from nse_ai_trader.scanner import Scanner
from nse_ai_trader.watchlist import Watchlist
from nse_ai_trader.metrics import classification_stats, performance, scorecard, trade_report
from nse_ai_trader.costmodel import cost_in_r, passes_cost_gate
from nse_ai_trader.model import prune_correlated
from nse_ai_trader.monitor import journal_pnl, live_signal_stats, period_limits_breached, readiness, should_retrain
from nse_ai_trader.optimize import optimize
from nse_ai_trader.store import update_store

SYMS = [f"STK{i:03d}.NS" for i in range(60)]
MONDAY = date(2026, 12, 7)


class FakeClock:
    def __init__(self, t): self.t = t
    def now(self): return self.t
    def sleep(self, s): self.t += timedelta(seconds=s)


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cfg = Config(data_dir=Path(cls.tmp.name), min_avg_turnover_cr=0.0, min_price=1.0)
        cls.prov = SyntheticProvider(asof=MONDAY)
        cls.hist = cls.prov.daily(SYMS)
        cls.panel = build_panel(cls.hist)
        cls.model = GapModel().fit(cls.panel)

    def test_no_lookahead(self):
        """Features for day t must not change if day t's High/Low/Close/Volume are altered."""
        df = self.hist[SYMS[0]]
        f1 = symbol_features(df)
        df2 = df.copy()
        df2.iloc[-1, df2.columns.get_indexer(["High", "Low", "Close", "Volume"])] = [1e6, 1e-6, 5.0, 9e9]
        f2 = symbol_features(df2)
        pd.testing.assert_series_equal(f1.iloc[-1][FEATURES[:1] + ["ret1", "rsi14", "atr_pct", "vol_ratio"]],
                                       f2.iloc[-1][FEATURES[:1] + ["ret1", "rsi14", "atr_pct", "vol_ratio"]])

    def test_scan(self):
        now = datetime.combine(MONDAY, time(9, 20), tzinfo=IST)
        scan = Scanner(self.prov, self.model, self.cfg).scan(SYMS, now=now)
        self.assertFalse(scan.empty)
        self.assertLessEqual(len(scan), 20)
        self.assertTrue(scan["score"].is_monotonic_decreasing)
        self.assertTrue((scan["gap_pct"] > 0).all())
        self.assertIn("signal", scan)

    def test_scan_without_model(self):
        now = datetime.combine(MONDAY, time(9, 20), tzinfo=IST)
        scan = Scanner(self.prov, None, self.cfg).scan(SYMS, now=now, refresh=True)
        self.assertFalse(scan.empty)

    def test_model_eval(self):
        r = GapModel().evaluate(self.panel)
        self.assertTrue(0.4 < r["auc"] < 0.8)

    def test_backtest(self):
        res, summ = walk_forward(self.panel, self.cfg, retrain_every=63)
        self.assertGreater(len(res), 100)
        self.assertIn("ai_top20_close", summ)

    def test_watchlist(self):
        wl = Watchlist(Path(self.tmp.name) / "wl.json")
        wl.add("TCS.NS", 4000.0)
        self.assertTrue(Watchlist(wl.path).items)           # persisted
        self.assertIn("TCS.NS", Watchlist(wl.path).items)
        wl.add("S1.NS", 10.0)
        self.assertTrue(wl.remove("S1.NS"))
        self.assertFalse(wl.remove("NOPE.NS"))
        wl.add(SYMS[0], 100.0)
        q = wl.refresh(self.prov, MONDAY)
        self.assertIn(SYMS[0], set(q["symbol"]))

    def test_risk_and_costs(self):
        rm = RiskManager(self.cfg)
        stop, target = rm.levels(100.0, 0.02)
        self.assertAlmostEqual(stop, 98.0)
        self.assertAlmostEqual(target, 104.0)
        qty = rm.size(100.0, stop, 1_000_000, 1_000_000)
        self.assertEqual(qty, 2000)  # risk-based 2500 shares, capped by 20% max position (Rs2L / Rs100)
        self.assertGreater(indian_costs(1e5, 1e5), 0)

    def test_engine_day(self):
        clock = FakeClock(datetime.combine(MONDAY, time(9, 10), tzinfo=IST))
        prov = SyntheticProvider(asof=MONDAY, clock=clock)
        cfg = Config(data_dir=Path(self.tmp.name) / "eng", min_avg_turnover_cr=0.0, min_price=1.0,
                     min_prob=0.0)  # flag everything so trades happen
        broker = PaperBroker(cfg.capital, cfg.slippage_bps)
        eng = Engine(cfg, prov, self.model, broker, Watchlist(cfg.watchlist_path), SYMS)
        trades = eng.run_day(clock=clock, sleep=clock.sleep)
        self.assertEqual(len(broker.positions), 0)          # all flat at the end
        self.assertGreater(len(trades), 0)
        self.assertTrue((cfg.journal_dir / f"trades_{MONDAY}.csv").exists())
        self.assertTrue(set(trades["reason"]) <= {"stop", "target", "square_off", "daily_loss_limit"})

    def test_metrics(self):
        c = classification_stats([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
        self.assertEqual((c["tp"], c["fp"], c["fn"], c["tn"]), (2, 1, 1, 1))
        self.assertAlmostEqual(c["precision_buy"], 2 / 3)
        p = performance(pd.Series([0.02, -0.01, 0.03, -0.02]))
        self.assertAlmostEqual(p["profit_factor"], 5 / 3)
        self.assertLess(p["max_drawdown_%"], 0)

    def test_prune_correlated(self):
        x = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0) * 2 + 1, "c": np.random.default_rng(1).normal(size=100)})
        self.assertEqual(prune_correlated(x), ["a", "c"])
        self.assertLessEqual(len(self.model.features), len(FEATURES))

    def test_bracket_backtest_and_oos_split(self):
        res, summ = walk_forward(self.panel, self.cfg, retrain_every=63)
        self.assertIn("ai_signals_bracket", summ)
        self.assertIn("profit_factor", summ["ai_signals_bracket"])

    def test_optimize_has_untouched_forward_block(self):
        out = optimize(self.panel, self.cfg, n_coarse=6, n_fine=4, retrain_every=63)
        self.assertIn("best_forward_test", out)
        self.assertGreater(len(out["best_forward_test"]), 0)
        self.assertTrue(set(out["best_params"]) >= {"stop_atr_mult", "target_r", "min_prob"})

    def test_store_incremental(self):
        cfg = Config(data_dir=Path(self.tmp.name) / "st")
        h1 = update_store(self.prov, SYMS[:3], cfg)
        h2 = update_store(self.prov, SYMS[:3], cfg)   # second call goes incremental, must not duplicate rows
        for s_ in SYMS[:3]:
            self.assertEqual(len(h1[s_]), len(h2[s_]))
            self.assertTrue(h2[s_].index.is_unique)

    def test_monitor_and_limits(self):
        cfg = Config(data_dir=Path(self.tmp.name) / "mon", capital=100_000)
        cfg.ensure_dirs()
        self.assertIsNone(period_limits_breached(cfg))
        pd.DataFrame({"pnl": [-3000.0, -2000.0]}).to_csv(cfg.journal_dir / "trades_2026-12-01.csv", index=False)
        self.assertEqual(journal_pnl(cfg, 5), -5000.0)
        self.assertEqual(period_limits_breached(cfg), "weekly loss limit")   # -5% < -4%
        need, _ = should_retrain(cfg, "synthetic")
        self.assertTrue(need)                                                 # also below the -3% cutoff
        self.assertEqual(live_signal_stats(cfg, "synthetic")["signals_scored"], 0)

    def test_model_competition(self):
        self.assertTrue(set(self.model.val_auc) <= {"hgb", "rf", "logit"})
        self.assertGreaterEqual(len(self.model.models), 1)
        p = self.model.predict(self.panel.dropna(subset=self.model.features).head(50))
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_cost_gate(self):
        cfg = Config()
        self.assertTrue(bool(passes_cost_gate(cfg, 0.02)))     # 0.2% cost / 2% stop = 0.1R
        self.assertFalse(bool(passes_cost_gate(cfg, 0.003)))   # 0.2% / 0.4% floor = 0.5R -> veto
        self.assertFalse(bool(passes_cost_gate(cfg, float("nan"))))

    def test_scorecard_and_trade_report(self):
        sc = scorecard(performance(pd.Series([0.01, 0.02, -0.005, 0.015] * 30)))
        self.assertIn("t_stat (>2 = significant)", sc.index)
        t = pd.DataFrame({"pnl": [100.0, -40.0, 60.0], "exit_time": ["a", "b", "c"]})
        r = trade_report(t)
        self.assertEqual((r["trades"], r["winners"], r["losers"]), (3, 2, 1))
        self.assertEqual(r["total_pnl"], 120.0)
        self.assertEqual(r["max_drawdown_rs"], -40.0)

    def test_readiness(self):
        cfg = Config(data_dir=Path(self.tmp.name) / "rdy", capital=100_000)
        cfg.ensure_dirs()
        checks = readiness(cfg, "synthetic")
        self.assertFalse(all(ok for _, ok, _ in checks))       # no journal -> not ready

    def test_dashboard_payload_and_server(self):
        import json as _json, threading, urllib.request
        from http.server import ThreadingHTTPServer
        from nse_ai_trader.dashboard import DashboardState, _handler, PAGE
        cfg = Config(data_dir=Path(self.tmp.name) / "dash", min_avg_turnover_cr=0.0, min_price=1.0)
        fixed = datetime.combine(MONDAY, time(9, 20), tzinfo=IST)
        st = DashboardState(cfg, self.prov, self.model, SYMS, lambda: fixed, demo=True, refresh=30)
        st.refresh_once()
        snap = st.snapshot()
        self.assertEqual(snap["status"], "ok")
        self.assertTrue(snap["demo"])
        self.assertLessEqual(len(snap["top"]), 20)
        self.assertGreater(len(snap["all"]), 20)           # every stock is listed, not just the top 20
        self.assertGreater(snap["recorded_today"], 0)      # market open -> prices were recorded
        self.assertIn("quality", snap)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _handler(st))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{srv.server_address[1]}"
            api = _json.loads(urllib.request.urlopen(base + "/api/scan", timeout=5).read())
            self.assertEqual(len(api["all"]), len(snap["all"]))
            self.assertIn("NSE + BSE AI Scanner", urllib.request.urlopen(base + "/", timeout=5).read().decode())
            # open price + current price are in the payload and in the downloadable CSV
            self.assertTrue(all("op" in r and "p" in r for r in api["all"]))
            resp = urllib.request.urlopen(base + "/download/all.csv", timeout=5)
            self.assertIn("attachment", resp.headers["Content-Disposition"])
            import csv as _csv, io as _io
            rows = list(_csv.DictReader(_io.StringIO(resp.read().decode("utf-8-sig"))))
            self.assertEqual(len(rows), len(api["all"]))
            self.assertIn("open_price", rows[0]); self.assertIn("current_price", rows[0])
            self.assertTrue(all(float(r["open_price"]) > 0 and float(r["current_price"]) > 0 for r in rows))
        finally:
            srv.shutdown(); srv.server_close()
        self.assertIn("DEMO", PAGE)

    def test_rotating_slices_cover_whole_market(self):
        from nse_ai_trader.dashboard import DashboardState
        uni = [f"DEMO{i:04d}.NS" for i in range(1300)]
        cfg = Config(data_dir=Path(self.tmp.name) / "rot", min_avg_turnover_cr=0.0, min_price=1.0,
                     hot_size=50, slice_size=400)
        fixed = datetime.combine(MONDAY, time(9, 20), tzinfo=IST)
        st = DashboardState(cfg, SyntheticProvider(asof=MONDAY), self.model, uni, lambda: fixed, demo=True, refresh=30)
        for _ in range(4):                       # 4 cycles x 400 >= 1300
            st.refresh_once()
        snap = st.snapshot()
        self.assertEqual(snap["status"], "ok")
        self.assertGreaterEqual(snap["loaded"], 1290)       # whole market now has live data
        self.assertEqual(len(snap["all"]), snap["loaded"])
        self.assertLessEqual(snap["fetched"], 50 + 400 + 5)  # a cycle never fetches more than hot + slice

    def test_universe_parse_load_and_dedupe(self):
        from nse_ai_trader.universe import load_universe, parse_bse_json, parse_nse_csv
        nse = parse_nse_csv("SYMBOL,NAME OF COMPANY, SERIES\nDELTACORP,Delta Corp,EQ\nXYZ,Xyz,GB\nZAGGLE,Zaggle,BE\n")
        self.assertEqual([x[0] for x in nse], ["DELTACORP", "ZAGGLE"])      # GB series excluded
        bse = parse_bse_json({"Table": [{"SCRIP_CD": "532826", "scrip_id": "ZAGGLE", "Scrip_Name": "Zaggle", "Status": "Active"},
                                        {"SCRIP_CD": "540001", "scrip_id": "ONLYBSE", "Scrip_Name": "Only Bse", "Status": "Active"},
                                        {"SCRIP_CD": "1", "scrip_id": "DEAD", "Status": "Suspended"}]})
        self.assertEqual([b[0] for b in bse], ["532826", "540001"])
        cfg = Config(data_dir=Path(self.tmp.name) / "uni", exchange="BOTH")
        cfg.ensure_dirs()
        (cfg.data_dir / "universe.txt").write_text("DELTACORP\nZAGGLE\n")
        (cfg.data_dir / "universe_bse.txt").write_text("532826\n540001\n")
        pd.DataFrame([("532826.BO", "Zaggle", "BSE", "ZAGGLE"), ("540001.BO", "Only Bse", "BSE", "ONLYBSE")],
                     columns=["ticker", "name", "exchange", "alias"]).to_csv(cfg.data_dir / "universe_meta.csv", index=False)
        u = load_universe(cfg)
        self.assertEqual(u, ["DELTACORP.NS", "ZAGGLE.NS", "540001.BO"])       # dual-listed ZAGGLE not doubled
        self.assertEqual(load_universe(Config(data_dir=cfg.data_dir, exchange="NSE")), ["DELTACORP.NS", "ZAGGLE.NS"])

    def test_liquid_subset_and_microcaps_still_listed(self):
        from nse_ai_trader.features import liquid_subset
        sub = liquid_subset(self.hist, 10)
        self.assertEqual(len(sub), 10)
        t = {s: float((d["Close"] * d["Volume"]).tail(60).mean()) for s, d in self.hist.items()}
        self.assertEqual(set(sub), set(sorted(t, key=t.get, reverse=True)[:10]))
        # AI top list filters out sub-Rs20 stocks, but the full frame must still contain them
        cfg = Config(data_dir=Path(self.tmp.name) / "micro")
        sc = Scanner(self.prov, self.model, cfg)
        base = sc.base(SYMS, MONDAY)
        cur = sc.fetch_current(SYMS, MONDAY)
        cur.loc[SYMS[0], ["open", "high", "low", "last"]] = [1.6, 1.7, 1.55, 1.65]   # a Rs1.6 stock
        full = sc.evaluate(base, cur, datetime.combine(MONDAY, time(9, 20), tzinfo=IST))
        self.assertIn(SYMS[0], full.index)
        self.assertFalse(bool(full.loc[SYMS[0], "liquid"]))
        self.assertNotIn(SYMS[0], set(sc.rank(full)["symbol"]))

    def test_history_cache_follows_the_stock_list(self):
        cfg = Config(data_dir=Path(self.tmp.name) / "cachekey")
        sc = Scanner(self.prov, None, cfg)
        self.assertEqual(len(sc.load_history(SYMS[:10], MONDAY)), 10)
        self.assertEqual(len(sc.load_history(SYMS[:25], MONDAY)), 25)    # bigger universe must not reuse the old cache

    def test_dead_symbols_are_skipped_not_retried(self):
        from nse_ai_trader.dashboard import DashboardState

        class P(SyntheticProvider):
            asked: list = []
            def daily(self, symbols, days=None):
                return super().daily([s for s in symbols if not s.startswith("DEAD")], days)
            def today_bar(self, symbols, today=None):
                P.asked += list(symbols)
                return super().today_bar([s for s in symbols if not s.startswith("DEAD")], today)

        uni = SYMS[:20] + ["DEAD1.NS", "DEAD2.NS"]          # e.g. renamed / delisted tickers
        cfg = Config(data_dir=Path(self.tmp.name) / "dead", min_avg_turnover_cr=0.0, min_price=1.0)
        fixed = datetime.combine(MONDAY, time(9, 20), tzinfo=IST)
        st = DashboardState(cfg, P(asof=MONDAY), self.model, uni, lambda: fixed, demo=True, refresh=30)
        st.refresh_once(); st.refresh_once()
        snap = st.snapshot()
        self.assertEqual(snap["status"], "ok")
        self.assertEqual(snap["no_history"], 2)
        self.assertFalse(any(s.startswith("DEAD") for s in P.asked))   # never asked Yahoo for them
        self.assertEqual(len(snap["all"]), 20)


    def test_recorder_and_study(self):
        from nse_ai_trader.recorder import SnapshotRecorder
        from nse_ai_trader.snapshot_study import load_snapshots, study
        cfg = Config(data_dir=Path(self.tmp.name) / "snap", min_price=1.0)
        rec = SnapshotRecorder(cfg)
        day = datetime(2026, 3, 2, tzinfo=IST)
        def rows(px_a, px_b):   # A gaps up and holds; B gaps up and fails
            return pd.DataFrame({"open": [102.0, 102.0], "high": [px_a, px_b], "low": [101.0, 99.0],
                                 "last": [px_a, px_b], "volume": [1e6, 1e6], "prev_close": [100.0, 100.0],
                                 "prob": [0.6, 0.4]}, index=["A.NS", "B.NS"])
        for d in (day, day + timedelta(days=1)):
            self.assertEqual(rec.write(d.replace(hour=9, minute=30), rows(103, 101)), 2)
            self.assertEqual(rec.write(d.replace(hour=15, minute=15), rows(106, 99)), 2)
        self.assertEqual(rec.write(day, pd.DataFrame()), 0)
        s = rec.summary()
        self.assertEqual(len(s), 2)
        snaps = load_snapshots(cfg)
        self.assertEqual(len(snaps), 8)
        res, perf = study(snaps, cfg, "09:30", "15:15", 0.5, 10)
        self.assertEqual(perf["holding_above_open"]["trades"], 2)       # only A holds above open, 2 days
        self.assertGreater(res["holding_above_open"].iloc[0], 0)         # A rose 103 -> 106
        self.assertGreater(res["failing_short"].iloc[0], 0)              # B fell 101 -> 99: short wins
        self.assertEqual(perf["holding_ai"]["trades"], 2)

    def test_hit_rate_counts_active_days_only(self):
        r = pd.Series([0.01, 0.0, 0.0, -0.01, 0.0, 0.02])
        p = performance(r)
        self.assertAlmostEqual(p["hit_rate_%"], 200 / 3, places=4)       # 2 of 3 trading days
        self.assertEqual(p["active_days"], 3)
        self.assertAlmostEqual(p["exposure_%"], 50.0)

    def test_model_quality_labels(self):
        from nse_ai_trader.dashboard import model_quality
        class M: pass
        self.assertEqual(model_quality(None)["level"], "none")
        m = M(); m.holdout = {"auc": 0.536, "avg_ret_top_by_prob_%": -0.14, "avg_ret_all_gapups_%": -0.05}
        q = model_quality(m); self.assertEqual(q["level"], "weak"); self.assertIn("WEAK", q["text"])
        m.holdout["auc"] = 0.58; self.assertEqual(model_quality(m)["level"], "modest")
        m.holdout["auc"] = 0.65; self.assertEqual(model_quality(m)["level"], "decent")
        self.assertEqual(model_quality(M())["level"], "unverified")


if __name__ == "__main__":
    unittest.main()
