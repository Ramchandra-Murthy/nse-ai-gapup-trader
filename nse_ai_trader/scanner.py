"""Opening scanner: run at/after 09:15 IST, returns the top-N gap-up names ranked by the AI score."""
from __future__ import annotations

import logging
import pickle
from datetime import datetime

import pandas as pd

from .config import IST, MINUTES_IN_SESSION, Config
from .data import today_bars
from .features import FEATURES, add_cross_sectional, symbol_features
from .model import GapModel
from .ranking import rank_candidates
from .store import update_store

log = logging.getLogger(__name__)


class Scanner:
    def __init__(self, provider, model: GapModel | None, cfg: Config):
        self.provider, self.model, self.cfg = provider, model, cfg

    # ---------------------------------------------------------------- history (cached per day)
    def load_history(self, symbols: list[str], today, refresh: bool = False) -> dict[str, pd.DataFrame]:
        self.cfg.ensure_dirs()
        f = self.cfg.cache_dir / f"daily_{self.provider.name}_{self.cfg.exchange}_{today}.pkl"
        if f.exists() and not refresh:
            return pickle.loads(f.read_bytes())
        hist = update_store(self.provider, symbols, self.cfg)
        f.write_bytes(pickle.dumps(hist))
        return hist

    # ---------------------------------------------------------------- scan
    def scan(self, symbols: list[str], now: datetime | None = None, refresh: bool = False) -> pd.DataFrame:
        now = now or datetime.now(IST)
        today = now.date()
        history = self.load_history(symbols, today, refresh)
        intraday = self.provider.intraday(symbols, "1m")

        rows = []
        for s in symbols:
            hist, bars = history.get(s), today_bars(intraday.get(s), today)
            if hist is None or bars.empty:
                continue
            prior = hist[hist.index < pd.Timestamp(today)]
            if len(prior) < 80:
                continue
            o = float(bars["Open"].iloc[0])
            pseudo = pd.DataFrame({"Open": [o], "High": [o], "Low": [o], "Close": [o], "Volume": [0.0]},
                                  index=[pd.Timestamp(today)])
            f = symbol_features(pd.concat([prior, pseudo])).iloc[-1].to_dict()
            last = float(bars["Close"].iloc[-1])
            avg_vol = float(prior["Volume"].tail(20).mean())
            expected = avg_vol * len(bars) / MINUTES_IN_SESSION
            f.update(symbol=s, date=pd.Timestamp(today), price=last,
                     live_pct=(last / f["prev_close"] - 1) * 100,
                     since_open_pct=(last / o - 1) * 100,
                     rvol_live=float(bars["Volume"].sum() / expected) if expected > 0 else float("nan"),
                     bars=len(bars))
            rows.append(f)
        if not rows:
            return pd.DataFrame()

        df = add_cross_sectional(pd.DataFrame(rows))
        if self.model is not None and self.model.is_fitted:
            feats = getattr(self.model, "features", FEATURES)
            ok = df[feats].notna().all(axis=1)
            df["prob"] = float("nan")
            if ok.any():
                df.loc[ok, "prob"] = self.model.predict(df.loc[ok])
        top = rank_candidates(df, self.cfg, use_prob=self.model is not None).copy()
        if top.empty:
            return top
        top["gap_pct"] = top["gap"] * 100
        top["signal"] = top["prob"].ge(self.cfg.min_prob) if "prob" in top else False
        top.insert(0, "rank", range(1, len(top) + 1))
        cols = ["rank", "symbol", "price", "open", "prev_close", "gap_pct", "live_pct", "since_open_pct",
                "prob", "score", "rvol_live", "atr_pct", "signal"]
        top = top[[c for c in cols if c in top.columns]].reset_index(drop=True)
        self.cfg.ensure_dirs()
        top.to_csv(self.cfg.scans_dir / f"scan_{now:%Y-%m-%d_%H%M}.csv", index=False)
        return top
