import tempfile
import unittest
from pathlib import Path

from nse_ai_trader import st_views as V
from nse_ai_trader.streamlit_support import build_state


class StreamlitViewsTest(unittest.TestCase):
    def test_views_from_a_real_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = build_state(str(Path(tmp) / "data"), synthetic=True, demo_size=60)
            state.refresh_once()
            p = state.snapshot()
            self.assertEqual(p["status"], "ok", p.get("error"))
            allf = V.all_stocks_df(p)
            self.assertGreater(len(allf), 10)
            for col in ("symbol", "open_price", "current_price", "quote_age_s"):
                self.assertIn(col, allf.columns)
            self.assertEqual(list(V.desk_setups_df(p).columns[:3]), ["Symbol", "Strategy", "Status"])
            self.assertIn("Open P&L Rs (after est. costs)", V.desk_positions_df(p).columns)
            self.assertIn("Net P&L Rs", V.desk_closed_df(p).columns)
            self.assertIn("Why", V.desk_blocked_df(p).columns)
            self.assertTrue(V.desk_headline(p).startswith("Today:"))

    def test_empty_payload_does_not_crash(self):
        p = {"status": "loading"}
        self.assertTrue(V.all_stocks_df(p).empty)
        self.assertTrue(V.desk_setups_df(p).empty)
        self.assertIsInstance(V.desk_headline(p), str)


if __name__ == "__main__":
    unittest.main()
