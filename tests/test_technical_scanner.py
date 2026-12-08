from __future__ import annotations

import unittest
from datetime import datetime

import numpy as np
import pandas as pd

from nse_ai_trader.technical_scanner import COLUMNS, TechnicalScanner, _atr, _rsi


class TechnicalScannerTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 8, 10, 0)
        index = pd.bdate_range(end="2026-12-07", periods=80)
        close = np.linspace(100, 145, len(index))
        self.history = pd.DataFrame({
            "Open": close - 0.5,
            "High": close + 1.5,
            "Low": close - 1.5,
            "Close": close,
            "Volume": np.full(len(index), 100_000.0),
        }, index=index)

    def test_indicator_values_are_finite(self):
        self.assertTrue(np.isfinite(_rsi(self.history["Close"])))
        self.assertTrue(np.isfinite(_atr(self.history)))

    def test_scan_uses_existing_history_and_live_frame(self):
        scanner = TechnicalScanner()
        live = pd.DataFrame({"price": [146.0]}, index=["TEST.NS"])
        result = scanner.scan({"TEST.NS": self.history}, live, self.now)

        self.assertEqual(list(result.columns), COLUMNS)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["symbol"], "TEST.NS")
        self.assertEqual(result.iloc[0]["price"], 146.0)
        self.assertEqual(result.iloc[0]["price_source"], "Cached live bar")
        self.assertEqual(result.iloc[0]["sector"], "Unclassified")
        self.assertGreaterEqual(result.iloc[0]["technical_score"], 0)
        self.assertLessEqual(result.iloc[0]["technical_score"], 100)
        self.assertIn(result.iloc[0]["signal_alignment_pct"], (0, 25, 50, 75, 100))
        self.assertIn(result.iloc[0]["risk_band"], ("Low", "Medium", "High"))

    def test_scan_falls_back_to_last_completed_close(self):
        result = TechnicalScanner().scan(
            {"TEST.BO": self.history}, pd.DataFrame(), self.now
        )
        self.assertEqual(result.iloc[0]["price"], 145.0)
        self.assertEqual(result.iloc[0]["price_source"], "Prior close")
        self.assertEqual(result.iloc[0]["exchange"], "BSE")

    def test_today_candle_is_excluded(self):
        with_today = self.history.copy()
        with_today.loc[pd.Timestamp("2026-12-08")] = [1000, 1100, 900, 1050, 1_000_000]
        scanner = TechnicalScanner()
        first = scanner.scan({"TEST.NS": self.history}, pd.DataFrame(), self.now, force_history=True)
        second = scanner.scan({"TEST.NS": with_today}, pd.DataFrame(), self.now, force_history=True)
        self.assertEqual(first.iloc[0]["rsi"], second.iloc[0]["rsi"])
        self.assertEqual(first.iloc[0]["macd"], second.iloc[0]["macd"])

    def test_empty_history_returns_stable_schema(self):
        result = TechnicalScanner().scan({}, pd.DataFrame(), self.now)
        self.assertEqual(list(result.columns), COLUMNS)
        self.assertTrue(result.empty)


if __name__ == "__main__":
    unittest.main()
