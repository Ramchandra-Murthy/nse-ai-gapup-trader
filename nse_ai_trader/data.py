"""Market-data providers: yfinance (live) and a synthetic provider (offline tests / demos)."""
from __future__ import annotations

import logging
import zlib
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from .config import IST, MARKET_OPEN, MINUTES_IN_SESSION

log = logging.getLogger(__name__)
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


# --------------------------------------------------------------------------- helpers
def _split(raw: pd.DataFrame | None, symbols: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if raw is None or len(raw) == 0:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in set(raw.columns.get_level_values(0)):  # field-first layout -> ticker-first
            raw = raw.swaplevel(axis=1)
        have = set(raw.columns.get_level_values(0))
        for s in symbols:
            if s in have:
                out[s] = raw[s].copy()
    elif len(symbols) == 1:
        out[symbols[0]] = raw.copy()
    return out


def _clean_daily(df: pd.DataFrame) -> pd.DataFrame:
    df = df[[c for c in OHLCV if c in df.columns]].dropna(subset=["Open", "Close"])
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].astype(float).sort_index()
    return df


def _clean_intraday(df: pd.DataFrame) -> pd.DataFrame:
    df = df[[c for c in OHLCV if c in df.columns]].dropna(subset=["Close"])
    idx = pd.to_datetime(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df.index = idx.tz_convert(IST)
    return df.astype(float).sort_index()


def today_bars(bars: pd.DataFrame | None, today: date) -> pd.DataFrame:
    """Rows of an intraday frame that belong to `today` (IST)."""
    if bars is None or bars.empty:
        return pd.DataFrame(columns=OHLCV)
    return bars[np.array(bars.index.date) == today]


TODAY_COLS = ["open", "high", "low", "last", "volume"]


def _today_frame(rows: dict) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=TODAY_COLS, dtype=float)
    return pd.DataFrame.from_dict(rows, orient="index", columns=TODAY_COLS).astype(float)


# --------------------------------------------------------------------------- yfinance
class YFinanceProvider:
    """Thin wrapper over yfinance. Note: Yahoo's NSE/BSE feed is unofficial and may be delayed."""

    name = "yfinance"

    def __init__(self, chunk: int = 80):
        self.chunk = chunk

    def _download(self, symbols: list[str], **kw) -> dict[str, pd.DataFrame]:
        import yfinance as yf

        out: dict[str, pd.DataFrame] = {}
        for i in range(0, len(symbols), self.chunk):
            part = symbols[i : i + self.chunk]
            try:
                raw = yf.download(part, group_by="ticker", auto_adjust=False,
                                  progress=False, threads=True, **kw)
            except Exception as exc:
                log.warning("yfinance chunk failed (%s..): %s", part[0], exc)
                continue
            out.update(_split(raw, part))
            log.info("yfinance: %d/%d symbols requested", min(i + self.chunk, len(symbols)), len(symbols))
        return out

    def daily(self, symbols: list[str], days: int) -> dict[str, pd.DataFrame]:
        start = (date.today() - timedelta(days=days)).isoformat()
        raw = self._download(symbols, start=start, interval="1d")
        return {s: _clean_daily(d) for s, d in raw.items() if len(d)}

    def today_bar(self, symbols: list[str], today: date, chunk: int = 150) -> pd.DataFrame:
        """Cheap live snapshot: today's daily bar (open / high / low / last / volume) per symbol.
        One light request per chunk instead of heavy 1-minute data, so thousands of stocks stay feasible."""
        import yfinance as yf

        rows = {}
        for i in range(0, len(symbols), chunk):
            part = symbols[i : i + chunk]
            try:
                raw = yf.download(part, period="5d", interval="1d", group_by="ticker", auto_adjust=False,
                                  progress=False, threads=True)
            except Exception as exc:
                log.warning("live chunk failed (%s..): %s", part[0], exc)
                continue
            for s, df in _split(raw, part).items():
                try:
                    df = _clean_daily(df)
                except Exception:
                    continue
                df = df[df.index == pd.Timestamp(today)]
                if len(df):
                    r = df.iloc[-1]
                    rows[s] = (r["Open"], r["High"], r["Low"], r["Close"], r.get("Volume", 0.0))
        return _today_frame(rows)

    def intraday(self, symbols: list[str], interval: str = "1m") -> dict[str, pd.DataFrame]:
        raw = self._download(symbols, period="1d", interval=interval, prepost=False)
        return {s: _clean_intraday(d) for s, d in raw.items() if len(d)}


# --------------------------------------------------------------------------- synthetic
class SyntheticProvider:
    """Deterministic fake market for tests/demos. A weak real signal is baked in
    (intraday drift ~ 0.15 * gap) so the model has something to find."""

    name = "synthetic"

    def __init__(self, asof: date | None = None, clock=None, seed: int = 7, n_days: int = 800):
        asof = asof or datetime.now(IST).date()
        self.today: date = pd.bdate_range(end=pd.Timestamp(asof), periods=1)[0].date()
        self.clock, self.seed, self.n_days = clock, seed, n_days
        self._cache: dict[str, dict] = {}

    def _gen(self, s: str) -> dict:
        if s in self._cache:
            return self._cache[s]
        rng = np.random.default_rng(zlib.crc32(s.encode()) + self.seed)
        n = self.n_days + 1  # last row = today
        dates = pd.bdate_range(end=pd.Timestamp(self.today), periods=n)
        gap = rng.normal(0.0, 0.01, n)
        intr = 0.15 * gap + rng.normal(0.0002, 0.012, n)
        close = rng.uniform(50, 2500) * np.cumprod((1 + gap) * (1 + intr))
        open_ = close / (1 + intr)
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
        vol = np.exp(rng.normal(np.log(2e6), 0.4, n))
        daily = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
                             index=dates)
        # today's minute path from open to (hidden) close
        m = MINUTES_IN_SESSION
        steps = intr[-1] / m + rng.normal(0, 0.0006, m)
        path = open_[-1] * np.cumprod(1 + steps)
        o = np.r_[open_[-1], path[:-1]]
        ts = pd.date_range(datetime.combine(self.today, MARKET_OPEN, tzinfo=IST), periods=m, freq="min")
        mv = vol[-1] / m * np.exp(rng.normal(0, 0.5, m))
        mins = pd.DataFrame({"Open": o, "High": np.maximum(o, path) * 1.0002,
                             "Low": np.minimum(o, path) * 0.9998, "Close": path, "Volume": mv}, index=ts)
        self._cache[s] = {"daily": daily, "intraday": mins}
        return self._cache[s]

    def daily(self, symbols, days=None):
        return {s: self._gen(s)["daily"].iloc[:-1].copy() for s in symbols}

    def today_bar(self, symbols, today=None) -> pd.DataFrame:
        k = self.minutes_available()
        rows = {}
        if k:
            for s in symbols:
                m = self._gen(s)["intraday"].iloc[:k]
                rows[s] = (m["Open"].iloc[0], m["High"].max(), m["Low"].min(), m["Close"].iloc[-1], m["Volume"].sum())
        return _today_frame(rows)

    def minutes_available(self) -> int:
        if self.clock is None:
            return 5
        start = datetime.combine(self.today, MARKET_OPEN, tzinfo=IST)
        mins = int((self.clock.now() - start).total_seconds() // 60) + 1
        return max(0, min(MINUTES_IN_SESSION, mins))

    def intraday(self, symbols, interval="1m"):
        k = self.minutes_available()
        if k == 0:
            return {}
        return {s: self._gen(s)["intraday"].iloc[:k].copy() for s in symbols}


# --------------------------------------------------------------------------- quotes
def latest_quotes(provider, symbols: list[str], today: date) -> pd.DataFrame:
    """last / prev_close / day change for a list of symbols (live if available, else last daily bar)."""
    if not symbols:
        return pd.DataFrame(columns=["last", "prev_close", "day_pct"])
    daily = provider.daily(symbols, 15)
    intra = provider.intraday(symbols, "1m")
    rows = {}
    for s in symbols:
        d = daily.get(s)
        if d is None or d.empty:
            continue
        prior = d[d.index < pd.Timestamp(today)]
        if prior.empty:
            continue
        prev_close = float(prior["Close"].iloc[-1])
        tb = today_bars(intra.get(s), today)
        last = float(tb["Close"].iloc[-1]) if len(tb) else float(d["Close"].iloc[-1])
        rows[s] = {"last": last, "prev_close": prev_close, "day_pct": (last / prev_close - 1) * 100}
    return pd.DataFrame.from_dict(rows, orient="index")
