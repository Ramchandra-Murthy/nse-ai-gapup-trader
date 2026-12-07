"""Local history store. QuantInsti ch.8: don't re-download everything each day - keep the old data
on disk and append the newest bars at the end of each session."""
from __future__ import annotations

import logging
import pickle

import pandas as pd

from .config import Config

log = logging.getLogger(__name__)


def _path(cfg: Config, provider_name: str):
    return cfg.data_dir / f"history_{provider_name}.pkl"


def load_store(cfg: Config, provider_name: str) -> dict[str, pd.DataFrame]:
    p = _path(cfg, provider_name)
    return pickle.loads(p.read_bytes()) if p.exists() else {}


def update_store(provider, symbols: list[str], cfg: Config, recent_days: int = 15) -> dict[str, pd.DataFrame]:
    """Full download for new/stale symbols, last `recent_days` for the rest, merged into the store."""
    cfg.ensure_dirs()
    store = load_store(cfg, provider.name)
    now = pd.Timestamp.today().normalize()
    need_full = [s for s in symbols
                 if s not in store or len(store[s]) < 200
                 or (now - store[s].index[-1]).days > recent_days - 3]
    need_inc = [s for s in symbols if s not in need_full]
    if need_full:
        for s, d in provider.daily(need_full, cfg.history_days).items():
            store[s] = d
    if need_inc:
        for s, d in provider.daily(need_inc, recent_days).items():
            merged = pd.concat([store[s], d])
            store[s] = merged[~merged.index.duplicated(keep="last")].sort_index()
    _path(cfg, provider.name).write_bytes(pickle.dumps(store))
    log.info("history store: %d full, %d incremental updates", len(need_full), len(need_inc))
    return {s: store[s] for s in symbols if s in store}
