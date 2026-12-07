from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from nse_ai_trader.technical_scanner import COLUMNS, TechnicalScanner, _atr, _rsi, _score


class FakeProvider:
    name = "fake"

    def __init__(self):
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=80)
        close = np.linspace(100, 145, len(idx))
        self.frame = pd.DataFrame({
            "Open": close - 0.5, "High": close + 1.5, "Low": close - 1.5,
            "Close": close, "Volume": np.full(len(idx), 100_000.0),
        }, index=idx)

    def daily(self, symbols, days):
        return {symbol: self.frame.copy() for symbol in symbols}

    def intraday(self, symbols, interval="1m"):
        return {symbol: pd.DataFrame({"Close": [146.0]}, index=[pd.Timestamp.now()])
                for symbol in symbols}


class TechnicalScannerTests(unittest.TestCase):
    def test_indicator_values_are_finite(self):
        provider = FakeProvider()
        frame = provider.frame
        self.assertTrue(np.isfinite(_rsi(frame["Close"])))
        self.assertTrue(np.isfinite(_atr(frame)))

    def test_score_is_bounded_and_labels_are_valid(self):
        score, confidence, risk, recommendation = _score(
            146, 140, 130, 58, 2.5, 3.0, 20_000_000, 145
        )
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)
        self.assertIn(confidence, (0, 25, 50, 75, 100))
        self.assertIn(risk, ("Low", "Medium", "High"))
        self.assertIn(recommendation, ("STRONG BUY", "BUY", "HOLD", "SELL", "STRONG SELL"))

    def test_scan_returns_requested_csv_schema_and_live_price(self):
        scanner = TechnicalScanner(FakeProvider())
        result = scanner.scan(["TEST.NS"])
        self.assertEqual(list(result.columns), COLUMNS)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["Symbol"], "TEST")
        self.assertEqual(result.iloc[0]["Price"], 146.0)
        self.assertEqual(result.iloc[0]["Sector"], "Unclassified")


if __name__ == "__main__":
    unittest.main()
