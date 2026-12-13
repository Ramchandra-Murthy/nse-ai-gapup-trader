"""Offline tests for the AI agent layer:  python -m unittest discover -s tests -v
No internet, no API key: the LLM is replaced by a scripted fake."""
import asyncio
import sys
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from nse_ai_trader.config import IST, Config
from nse_ai_trader.data import SyntheticProvider
from nse_ai_trader.features import build_panel
from nse_ai_trader.model import GapModel
from nse_ai_trader.recorder import SnapshotRecorder
from trader_agent import memory
from trader_agent.analyser_tools import build_tools, model_auc
from trader_agent.analyst import Briefing, apply_policy, make_briefing
from trader_agent.core import ExecutionContext, LlmClient, LlmResponse, Message, ToolCall, ToolResult
from trader_agent.edge import scanner_edge
from trader_agent.grounding import ungrounded_numbers

SYMS = [f"STK{i:03d}.NS" for i in range(40)]


def run(coro):
    return asyncio.run(coro)


def tools_by_name(cfg):
    return {t.name: t for t in build_tools(cfg)}


def call(tool, **kw):
    return run(tool.execute(ExecutionContext(), **kw))


class Grounding(unittest.TestCase):
    EVIDENCE = ["RELIANCE price 1274.00 gap -0.38% prob 0.2914 rvol 1.59", "2026-12-11 09:45 holdout auc=0.5412"]

    def test_supported_numbers_pass(self):
        ans = "RELIANCE at 1274 gapped down 0.38% (gap -0.4%), prob 0.29, AUC 0.54, top 3 picks, 5 days, on 2026-12-11 at 09:45"
        self.assertEqual(ungrounded_numbers(ans, self.EVIDENCE), [])

    def test_invented_numbers_flagged(self):
        bad = ungrounded_numbers("RELIANCE target 1350 and gap 2.75%, volume 1.59x", self.EVIDENCE)
        self.assertEqual(bad, ["1350", "2.75"])

    def test_tickers_with_digits_ignored(self):
        self.assertEqual(ungrounded_numbers("360ONE and 3IINFOLTD look odd", []), [])


class Edge(unittest.TestCase):
    def snaps(self, n_days, picks_better=True):
        rng = np.random.default_rng(1)
        rows = []
        for d in range(n_days):
            day = date(2026, 11, 2) + pd.Timedelta(days=d)
            noise = rng.normal(0, 0.003)
            for i in range(20):
                top = i < 10
                prob = 0.6 - i * 0.001 if top else 0.4
                r = (0.010 if (top and picks_better) else -0.002) + noise + rng.normal(0, 0.002)
                for minute, last in ((585, 100.0), (915, 100.0 * (1 + r))):
                    rows.append({"date": day, "minute": minute, "symbol": f"S{i}.NS", "open": 100.0, "last": last,
                                 "volume": 1e6, "prev_close": 99.0, "prob": prob})
        return pd.DataFrame(rows)

    def test_detects_real_edge_with_enough_days(self):
        _, s = scanner_edge(self.snaps(25, True), Config())
        self.assertEqual(s["days"], 25)
        self.assertGreater(s["avg_diff_%"], 0.5)
        self.assertGreater(s["t_stat"], 2)
        self.assertIn("beat", s["verdict"])

    def test_no_edge_reported_when_none(self):
        _, s = scanner_edge(self.snaps(25, False), Config())
        self.assertIn("No evidence", s["verdict"])

    def test_few_days_is_anecdotal(self):
        _, s = scanner_edge(self.snaps(3, True), Config())
        self.assertIn("anecdotal", s["verdict"])

    def test_empty(self):
        _, s = scanner_edge(pd.DataFrame(), Config())
        self.assertEqual(s["days"], 0)


class WithData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cfg = Config(data_dir=Path(cls.tmp.name), min_avg_turnover_cr=0.0, min_price=1.0)
        cls.cfg.ensure_dirs()
        hist = SyntheticProvider(asof=date(2026, 12, 7)).daily(SYMS)
        model = GapModel().fit(build_panel(hist))
        model.holdout = {"auc": 0.54, "avg_ret_top_by_prob_%": 0.1, "avg_ret_all_gapups_%": 0.05, "test_start": "2026-01-01"}
        model.save(cls.cfg.model_path)
        pd.DataFrame([
            {"rank": 1, "symbol": "AAA.NS", "price": 101.5, "open": 101.0, "prev_close": 99.0, "gap_pct": 2.02,
             "live_pct": 2.53, "since_open_pct": 0.5, "prob": 0.531, "score": 0.9, "rvol_live": 2.4,
             "atr_pct": 0.021, "signal": True},
            {"rank": 2, "symbol": "BBB.NS", "price": 52.3, "open": 52.0, "prev_close": 51.0, "gap_pct": 1.96,
             "live_pct": 2.55, "since_open_pct": 0.6, "prob": 0.488, "score": 0.8, "rvol_live": 1.1,
             "atr_pct": 0.018, "signal": False}]).to_csv(cls.cfg.scans_dir / "scan_2026-12-10_0935.csv", index=False)
        pd.DataFrame([{"symbol": "AAA.NS", "price": 101.5, "prev_close": 99.0, "open": 101.0, "gap_pct": 2.02,
                       "live_pct": 2.53, "since_open_pct": 0.5, "volume": 1e6, "rvol_live": 2.4, "prob": 0.531,
                       "liquid": True},
                      {"symbol": "ZZZ.NS", "price": 10.0, "prev_close": 10.5, "open": 10.4, "gap_pct": -0.95,
                       "live_pct": -4.76, "since_open_pct": -3.8, "volume": 1000, "rvol_live": 0.5, "prob": 0.3,
                       "liquid": False}]).to_csv(cls.cfg.data_dir / "latest_all.csv", index=False)

    def test_model_quality_tool_reports_weak(self):
        out = call(tools_by_name(self.cfg)["model_quality"])
        self.assertIn("weak", out.lower())
        self.assertEqual(model_auc(self.cfg), 0.54)

    def test_latest_scan_and_breadth(self):
        t = tools_by_name(self.cfg)
        scan = call(t["latest_scan"], top=5)
        self.assertIn("AAA.NS", scan)
        self.assertIn("STALE", scan)           # file is written today by the test, but named for an earlier scan day
        snap = call(t["market_snapshot"])
        self.assertIn("advancing 1", snap)
        self.assertIn("declining 1", snap)

    def test_memory_roundtrip(self):
        t = tools_by_name(self.cfg)
        call(t["save_note"], note="Flagged AAA on 2026-12-10")
        self.assertIn("AAA", call(t["recall_notes"]))

    def test_edge_tool_with_recorded_snapshots(self):
        rec = SnapshotRecorder(self.cfg)
        rows = pd.DataFrame({"open": [100.0] * 12, "high": 101.0, "low": 99.0, "last": 100.0, "volume": 1e6,
                             "prev_close": 99.0, "prob": np.linspace(0.3, 0.5, 12)},
                            index=[f"S{i}.NS" for i in range(12)])
        rec.write(datetime(2026, 12, 10, 9, 45, tzinfo=IST), rows)
        rec.write(datetime(2026, 12, 10, 15, 14, tzinfo=IST), rows.assign(last=100.5))
        out = call(tools_by_name(self.cfg)["scanner_edge_study"])
        self.assertIn("anecdotal", out)

    def test_policy_forces_low_confidence_on_weak_model(self):
        b = Briefing(headline="x", model_confidence="HIGH", picks=[], data_quality=[], risks=[], lessons=[])
        notes = apply_policy(b, 0.54)
        self.assertEqual(b.model_confidence, "LOW")
        self.assertTrue(notes)
        b.model_confidence = "medium"
        apply_policy(b, 0.62)
        self.assertEqual(b.model_confidence, "MEDIUM")

    def test_briefing_end_to_end_with_grounding_fix(self):
        cfg = self.cfg

        class Fake(LlmClient):
            def __init__(self):
                super().__init__("fake")
                self.n = 0
                self.requests = []

            async def generate(self, request):
                self.n += 1
                self.requests.append(request)
                if self.n == 1:
                    return LlmResponse(content=[
                        ToolCall(tool_call_id="a", name="model_quality", arguments={}),
                        ToolCall(tool_call_id="b", name="latest_scan", arguments={"top": 5})])
                good = {"headline": "Quiet open; AAA.NS gap 2.02% on rvol 2.4", "model_confidence": "HIGH",
                        "picks": ["AAA.NS | gap 2.02%, prob 0.531 | may fade"],
                        "data_quality": ["scan may be stale"], "risks": ["weak model"], "lessons": ["AUC 0.54"]}
                if self.n == 2:   # invents a target price
                    bad = dict(good, picks=["AAA.NS | target 187.35 | may fade"])
                    return LlmResponse(content=[ToolCall(tool_call_id="c", name="final_answer",
                                                         arguments={"output": bad})])
                return LlmResponse(content=[ToolCall(tool_call_id="d", name="final_answer",
                                                     arguments={"output": good})])

        fake = Fake()
        res = run(make_briefing(cfg, llm=fake))
        self.assertEqual(res["fixes"], 1)                       # the invented 187.35 was caught and fixed
        self.assertEqual(res["ungrounded"], [])
        md = res["markdown"]
        self.assertIn("Confidence: **LOW**", md)               # weak model forces LOW although the LLM said HIGH
        self.assertNotIn("187.35", md)
        self.assertIn("Analysis only", md)
        self.assertTrue(Path(res["path"]).exists())
        self.assertIn("AAA.NS", memory.recent_notes(cfg.data_dir))
        # the correction prompt reached the model
        last_user = [i for i in fake.requests[-1].contents if isinstance(i, Message) and i.role == "user"][-1]
        self.assertIn("187.35", last_user.content)


if __name__ == "__main__":
    unittest.main()
