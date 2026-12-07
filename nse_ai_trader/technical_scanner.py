"""Broad technical market scan for the dashboard.

The composite score is a transparent rules-based technical score, not a trained ML
prediction. Sector is intentionally "Unclassified" until a reliable sector master is
provided; this avoids inventing classifications.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = [
    "Symbol", "Exchange", "Sector", "Price", "Avg Turnover (₹)", "Trend",
    "RSI", "MACD", "ATR", "AI Score", "Confidence", "Risk", "Recommendation",
]


def _rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    if len(close) <= period:
        return float("nan")
    g, l = float(gain.iloc[-1]), float(loss.iloc[-1])
    if l == 0:
        return 100.0 if g > 0 else 50.0
    return 100.0 - (100.0 / (1.0 + g / l))


def _atr(frame: pd.DataFrame, period: int = 14) -> float:
    previous = frame["Close"].shift(1)
    tr = pd.concat(
        [(frame["High"] - frame["Low"]), (frame["High"] - previous).abs(),
         (frame["Low"] - previous).abs()], axis=1,
    ).max(axis=1)
    value = tr.rolling(period, min_periods=period).mean().iloc[-1]
    return float(value) if pd.notna(value) else float("nan")


def _score(price: float, ema20: float, ema50: float, rsi: float,
           macd: float, atr: float, turnover: float, previous_close: float) -> tuple[int, int, str, str]:
    """Return score, confidence, risk and recommendation using documented rules."""
    trend_points = 30 if price > ema20 and ema20 > ema50 else (
        15 if price > ema20 or ema20 > ema50 else 0
    )
    macd_points = 20 if macd > 0 else 0
    rsi_points = 20 if 50 <= rsi <= 65 else (12 if 40 <= rsi < 50 or 65 < rsi <= 70 else 4)
    momentum = (price / previous_close - 1) * 100 if previous_close > 0 else 0
    momentum_points = 15 if momentum > 1 else (10 if momentum > 0 else (5 if momentum > -1 else 0))
    liquidity_points = 15 if turnover >= 5e7 else (10 if turnover >= 1e7 else (5 if turnover >= 1e6 else 0))
    score = int(round(trend_points + macd_points + rsi_points + momentum_points + liquidity_points))

    signals = [price > ema20, ema20 > ema50, macd > 0, 50 <= rsi <= 65]
    confidence = int(round(sum(signals) / len(signals) * 100))
    atr_pct = atr / price * 100 if price > 0 and math.isfinite(atr) else float("nan")
    risk = "High" if not math.isfinite(atr_pct) or atr_pct >= 5 else (
        "Medium" if atr_pct >= 3 else "Low"
    )
    recommendation = (
        "STRONG BUY" if score >= 80 else "BUY" if score >= 65 else
        "HOLD" if score >= 45 else "SELL" if score >= 25 else "STRONG SELL"
    )
    return score, confidence, risk, recommendation


class TechnicalScanner:
    """Daily-indicator scanner with 15-minute daily-history cache and fresh intraday quotes."""

    def __init__(self, provider, exchange: str = "NSE", history_ttl: int = 900):
        self.provider = provider
        self.exchange = exchange
        self.history_ttl = history_ttl
        self._history: dict[str, pd.DataFrame] = {}
        self._history_at = 0.0
        self._symbols: tuple[str, ...] = ()

    def _daily_history(self, symbols: list[str], force: bool = False) -> dict[str, pd.DataFrame]:
        now = time.monotonic()
        key = tuple(symbols)
        if force or key != self._symbols or not self._history or now - self._history_at >= self.history_ttl:
            self._history = self.provider.daily(symbols, 120)
            self._history_at = now
            self._symbols = key
        return self._history

    def scan(self, symbols: list[str], force_history: bool = False) -> pd.DataFrame:
        if not symbols:
            return pd.DataFrame(columns=COLUMNS)
        history = self._daily_history(symbols, force_history)
        try:
            intraday = self.provider.intraday(symbols, "1m")
        except Exception as exc:
            log.warning("Intraday quote refresh failed; using latest daily closes: %s", exc)
            intraday = {}

        rows: list[dict[str, Any]] = []
        for symbol in symbols:
            frame = history.get(symbol)
            if frame is None or frame.empty or len(frame) < 55:
                continue
            frame = frame.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
            if len(frame) < 55:
                continue
            close = frame["Close"].astype(float)
            ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
            ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
            ema12 = close.ewm(span=12, adjust=False).mean()
            ema26 = close.ewm(span=26, adjust=False).mean()
            macd = float((ema12 - ema26).iloc[-1])
            rsi = _rsi(close)
            atr = _atr(frame)
            previous_close = float(close.iloc[-1])
            live = intraday.get(symbol)
            price = float(live["Close"].dropna().iloc[-1]) if live is not None and not live.empty else previous_close
            avg_turnover = float((frame["Close"] * frame["Volume"]).tail(20).mean())
            if not all(math.isfinite(x) for x in (price, ema20, ema50, rsi, macd, atr, avg_turnover)):
                continue
            score, confidence, risk, recommendation = _score(
                price, ema20, ema50, rsi, macd, atr, avg_turnover, previous_close
            )
            trend = "Bullish" if price > ema20 and ema20 > ema50 else (
                "Bearish" if price < ema20 and ema20 < ema50 else "Neutral"
            )
            rows.append({
                "Symbol": symbol.removesuffix(".NS").removesuffix(".BO"),
                "Exchange": "BSE" if symbol.endswith(".BO") else self.exchange,
                "Sector": "Unclassified",
                "Price": round(price, 2),
                "Avg Turnover (₹)": round(avg_turnover, 2),
                "Trend": trend,
                "RSI": round(rsi, 2),
                "MACD": round(macd, 2),
                "ATR": round(atr, 2),
                "AI Score": score,
                "Confidence": confidence,
                "Risk": risk,
                "Recommendation": recommendation,
            })
        if not rows:
            return pd.DataFrame(columns=COLUMNS)
        return pd.DataFrame(rows, columns=COLUMNS).sort_values(
            ["AI Score", "Confidence", "Avg Turnover (₹)"], ascending=False
        ).reset_index(drop=True)
