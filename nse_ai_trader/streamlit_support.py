"""Builds the same DashboardState the command line uses, for the Streamlit page (no Streamlit import here)."""
from __future__ import annotations

import threading
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .config import IST, Config
from .dashboard import DashboardState
from .model import GapModel
from .universe import ensure_universe, load_meta, load_universe



def build_state(data_dir: str = "data", exchange: str = "BOTH", refresh: int = 30,
                synthetic: bool = False, demo_size: int = 0) -> DashboardState:
    from .data import SyntheticProvider, YFinanceProvider
    cfg = Config(data_dir=Path(data_dir), exchange=exchange)
    cfg.ensure_dirs()
    if synthetic and demo_size > 0:
        universe = [f"DEMO{i:04d}.{'NS' if i % 2 == 0 else 'BO'}" for i in range(demo_size)]
    else:
        if not synthetic:
            ensure_universe(cfg)
        universe = load_universe(cfg)
    provider = SyntheticProvider() if synthetic else YFinanceProvider()
    model = GapModel.load(cfg.model_path)
    if synthetic:
        from datetime import time
        fixed = datetime.combine(provider.today, time(9, 20), tzinfo=IST)
        now_fn = lambda: fixed                                                   # noqa: E731
    else:
        now_fn = lambda: datetime.now(IST)                                       # noqa: E731
    cfg = replace(cfg, refresh_seconds=refresh)
    return DashboardState(cfg, provider, model, universe, now_fn, synthetic, refresh, meta=load_meta(cfg))


def start_background(state: DashboardState) -> threading.Event:
    stop = threading.Event()
    threading.Thread(target=state.loop, args=(stop,), daemon=True).start()
    return stop
