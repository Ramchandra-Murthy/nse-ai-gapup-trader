"""Opening / live scanner over the whole market.

Two layers:
  * base  - features from PRIOR days, computed once per day from the history store (slow, cached);
  * cur   - today's open/high/low/last/volume per symbol (one cheap daily bar each, refreshed continuously).
evaluate() joins them vectorised, adds the model probability, and rank() picks the AI top-N.
"""
from __future__ import annotations

import hashlib
import logging
import pickle
from datetime import datetime

import pandas as pd

from .config import IST, Config
from .costmodel import passes_cost_gate
from .features import FEATURES, build_base, live_frame
from .model import GapModel
from .ranking import rank_candidates
from .store import update_store

log = logging.getLogger(__name__)
TOP_COLS = ["rank", "symbol", "price", "open", "prev_close", "gap_pct", "live_pct", "since_open_pct",
            "prob", "score", "rvol_live", "atr_pct", "signal"]


class Scanner:
    def __init__(self, provider, model: GapModel | None, cfg: Config):
        self.provider, self.model, self.cfg = provider, model, cfg
        self._base: pd.DataFrame | None = None
        self._base_key = None
        # Raw daily history is shared with dashboard modules that derive indicators.
        self.history_data: dict[str, pd.DataFrame] = {}

    # ---------------------------------------------------------------- history (cached per day)
    def load_history(self, symbols: list[str], today, refresh: bool = False) -> dict[str, pd.DataFrame]:
        self.cfg.ensure_dirs()
        key = hashlib.md5(",".join(symbols).encode()).hexdigest()[:10]   # cache is per stock list, not just per day
        f = self.cfg.cache_dir / f"daily_{self.provider.name}_{key}_{today}.pkl"
        if f.exists() and not refresh:
            return pickle.loads(f.read_bytes())
        hist = update_store(self.provider, symbols, self.cfg)
        f.write_bytes(pickle.dumps(hist))
        return hist

    def base(self, symbols: list[str], today, refresh: bool = False) -> pd.DataFrame:
        # Include the actual symbols in the key: two different universes can have equal lengths.
        key = (str(today), tuple(symbols))
        if self._base is None or self._base_key != key or refresh:
            self.history_data = self.load_history(symbols, today, refresh)
            self._base = build_base(self.history_data, today)
            self._base_key = key
        return self._base

    # ---------------------------------------------------------------- live
    def fetch_current(self, symbols: list[str], today) -> pd.DataFrame:
        return self.provider.today_bar(symbols, today)

    def evaluate(self, base: pd.DataFrame, cur: pd.DataFrame, now: datetime) -> pd.DataFrame:
        df = live_frame(base, cur, now, self.cfg.min_avg_turnover_cr * 1e7)
        if df.empty:
            return df
        df["prob"] = float("nan")
        if self.model is not None and self.model.is_fitted:
            feats = getattr(self.model, "features", FEATURES)
            ok = df[feats].notna().all(axis=1)
            if ok.any():
                df.loc[ok, "prob"] = self.model.predict(df.loc[ok])
        df["liquid"] = (df["avg_turnover"] >= self.cfg.min_avg_turnover_cr * 1e7) & (df["open"] >= self.cfg.min_price)
        return df

    def rank(self, full: pd.DataFrame) -> pd.DataFrame:
        if full.empty:
            return full
        top = rank_candidates(full, self.cfg, use_prob=self.model is not None and self.model.is_fitted).copy()
        if top.empty:
            return top
        top["signal"] = top["prob"].ge(self.cfg.min_prob) & passes_cost_gate(self.cfg, top["atr_pct"])
        top.insert(0, "rank", range(1, len(top) + 1))
        return top[[c for c in TOP_COLS if c in top.columns]].reset_index(drop=True)

    # ---------------------------------------------------------------- one-shot scan
    def scan(self, symbols: list[str], now: datetime | None = None, refresh: bool = False,
             return_all: bool = False):
        now = now or datetime.now(IST)
        today = now.date()
        base = self.base(symbols, today, refresh)
        cur = self.fetch_current(symbols, today)
        full = self.evaluate(base, cur, now)
        top = self.rank(full)
        self.cfg.ensure_dirs()
        if len(top):
            top.to_csv(self.cfg.scans_dir / f"scan_{now:%Y-%m-%d_%H%M}.csv", index=False)
        if len(full):
            full.sort_values("live_pct", ascending=False)[
                ["symbol", "price", "prev_close", "open", "gap_pct", "live_pct", "since_open_pct", "volume",
                 "rvol_live", "prob", "liquid"]].to_csv(self.cfg.data_dir / "latest_all.csv", index=False)
        return (top, full) if return_all else top
