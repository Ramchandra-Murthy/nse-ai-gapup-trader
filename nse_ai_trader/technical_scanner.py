"""Transparent rules-based technical scan using the dashboard's cached daily history.

This module deliberately does not fetch data. It consumes Scanner's existing history
cache and the dashboard's already-fetched live quote frame, avoiding duplicate Yahoo
Finance requests and any full-universe 1-minute download.
"""
from __future__ import annotations

import math
import time
from datetime import datetime
from typing import Mapping

import pandas as pd

COLUMNS = [
    "symbol", "exchange", "sector", "price", "price_source", "avg_turnover",
    "trend", "rsi", "macd", "atr", "technical_score",
    "signal_alignment_pct", "risk_band", "momentum_pct",
]


def _rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    if len(close) <= period:
        return float("nan")
    avg_gain, avg_loss = float(gain.iloc[-1]), float(loss.iloc[-1])
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    return 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))


def _atr(frame: pd.DataFrame, period: int = 14) -> float:
    previous = frame["Close"].shift(1)
    true_range = pd.concat(
        [
            frame["High"] - frame["Low"],
            (frame["High"] - previous).abs(),
            (frame["Low"] - previous).abs(),
        ],
        axis=1,
    ).max(axis=1)
    value = true_range.rolling(period, min_periods=period).mean().iloc[-1]
    return float(value) if pd.notna(value) else float("nan")


def _indicators(frame: pd.DataFrame) -> dict[str, float] | None:
    required = ["High", "Low", "Close", "Volume"]
    if frame is None or frame.empty or any(c not in frame for c in required):
        return None
    clean = frame.dropna(subset=required).copy()
    if len(clean) < 55:
        return None

    close = clean["Close"].astype(float)
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = float((ema12 - ema26).iloc[-1])
    rsi = _rsi(close)
    atr = _atr(clean)
    previous_close = float(close.iloc[-1])
    avg_turnover = float((close * clean["Volume"].astype(float)).tail(20).mean())

    values = (ema20, ema50, macd, rsi, atr, previous_close, avg_turnover)
    if not all(math.isfinite(v) for v in values) or previous_close <= 0:
        return None
    return {
        "ema20": ema20,
        "ema50": ema50,
        "macd": macd,
        "rsi": rsi,
        "atr": atr,
        "previous_close": previous_close,
        "avg_turnover": avg_turnover,
    }


def _technical_score(
    price: float, ema20: float, ema50: float, rsi: float,
    macd: float, avg_turnover: float, previous_close: float,
) -> tuple[int, int, float]:
    """Return a 0-100 rules score, four-check alignment %, and daily momentum %."""
    trend_points = 30 if price > ema20 and ema20 > ema50 else (
        15 if price > ema20 or ema20 > ema50 else 0
    )
    macd_points = 20 if macd > 0 else 0
    rsi_points = 20 if 50 <= rsi <= 65 else (
        12 if 40 <= rsi < 50 or 65 < rsi <= 70 else 4
    )
    momentum = (price / previous_close - 1) * 100 if previous_close > 0 else 0.0
    momentum_points = 15 if momentum > 1 else (
        10 if momentum > 0 else (5 if momentum > -1 else 0)
    )
    liquidity_points = 15 if avg_turnover >= 5e7 else (
        10 if avg_turnover >= 1e7 else (5 if avg_turnover >= 1e6 else 0)
    )
    score = int(round(trend_points + macd_points + rsi_points + momentum_points + liquidity_points))
    checks = (price > ema20, ema20 > ema50, macd > 0, 50 <= rsi <= 65)
    alignment = int(round(sum(checks) / len(checks) * 100))
    return score, alignment, momentum


class TechnicalScanner:
    """Calculate indicators from supplied cached history; this class never fetches data."""

    def __init__(self, history_ttl: int = 900):
        self.history_ttl = history_ttl
        self._indicators: dict[str, dict[str, float]] = {}
        self._history_key: tuple | None = None
        self._indicators_at = 0.0

    def _refresh(self, history: Mapping[str, pd.DataFrame], today, force: bool) -> None:
        symbols = tuple(history.keys())
        key = (str(today), symbols)
        now = time.monotonic()
        if not force and key == self._history_key and now - self._indicators_at < self.history_ttl:
            return

        calculated: dict[str, dict[str, float]] = {}
        cutoff = pd.Timestamp(today)
        for symbol, frame in history.items():
            if frame is None or frame.empty:
                continue
            daily = frame.copy()
            idx = pd.to_datetime(daily.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            daily.index = idx.normalize()
            # Exclude today's possibly incomplete daily candle to prevent look-ahead.
            daily = daily[daily.index < cutoff]
            values = _indicators(daily)
            if values is not None:
                calculated[symbol] = values

        self._indicators = calculated
        self._history_key = key
        self._indicators_at = now

    def scan(
        self,
        history: Mapping[str, pd.DataFrame],
        live: pd.DataFrame,
        now: datetime,
        force_history: bool = False,
    ) -> pd.DataFrame:
        if not history:
            return pd.DataFrame(columns=COLUMNS)
        self._refresh(history, now.date(), force_history)

        rows = []
        for symbol, values in self._indicators.items():
            quote = live.loc[symbol] if live is not None and symbol in live.index else None
            price = values["previous_close"]
            price_source = "Prior close"
            if quote is not None:
                candidate = quote.get("price", quote.get("last", price))
                if pd.notna(candidate) and float(candidate) > 0:
                    price = float(candidate)
                    price_source = "Cached live bar"

            score, alignment, momentum = _technical_score(
                price, values["ema20"], values["ema50"], values["rsi"],
                values["macd"], values["avg_turnover"], values["previous_close"],
            )
            atr_pct = values["atr"] / price * 100 if price > 0 else float("nan")
            risk = "High" if not math.isfinite(atr_pct) or atr_pct >= 5 else (
                "Medium" if atr_pct >= 3 else "Low"
            )
            trend = "Bullish" if price > values["ema20"] and values["ema20"] > values["ema50"] else (
                "Bearish" if price < values["ema20"] and values["ema20"] < values["ema50"] else "Neutral"
            )
            rows.append({
                "symbol": symbol,
                "exchange": "BSE" if symbol.endswith(".BO") else "NSE",
                "sector": "Unclassified",
                "price": round(price, 2),
                "price_source": price_source,
                "avg_turnover": round(values["avg_turnover"], 2),
                "trend": trend,
                "rsi": round(values["rsi"], 2),
                "macd": round(values["macd"], 4),
                "atr": round(values["atr"], 2),
                "technical_score": score,
                "signal_alignment_pct": alignment,
                "risk_band": risk,
                "momentum_pct": round(momentum, 3),
            })

        if not rows:
            return pd.DataFrame(columns=COLUMNS)
        return pd.DataFrame(rows, columns=COLUMNS).sort_values(
            ["technical_score", "signal_alignment_pct", "avg_turnover"],
            ascending=False,
        ).reset_index(drop=True)
