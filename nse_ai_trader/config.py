from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)
MINUTES_IN_SESSION = 375


@dataclass
class Config:
    # --- storage -------------------------------------------------------
    data_dir: Path = Path("data")

    # --- universe / scanner -------------------------------------------
    exchange: str = "BOTH"           # NSE | BSE | BOTH (all NSE stocks + BSE-only stocks)
    top_n: int = 20                  # stocks thrown up at the open
    history_days: int = 900          # calendar days of daily history (>= 1 year for 52w high)
    min_price: float = 20.0          # skip penny stocks (Rs)
    min_avg_turnover_cr: float = 5.0  # 20d avg traded value, Rs crore
    min_gap_pct: float = 0.3         # open vs previous close, %
    max_gap_pct: float = 12.0        # ignore freak gaps (circuit / corporate action artefacts)
    min_prob: float = 0.52           # model probability needed to flag a TRADE signal

    # ranking weights (percentile ranks inside the filtered set)
    w_prob: float = 0.50
    w_gap: float = 0.30
    w_vol: float = 0.20

    # --- live dashboard / scanning cadence ---------------------------------
    refresh_seconds: int = 30        # dashboard cycle length
    hot_size: int = 250              # biggest movers re-fetched EVERY cycle (plus the watchlist)
    slice_size: int = 500            # rest of the market is refreshed in rotating slices of this size
    train_symbols: int = 500         # model trains on the N most liquid stocks (0 = all); scanning covers everything

    record_snapshots: bool = True    # dashboard saves every fetched price while the market is open (data/snapshots/)

    # --- risk / execution (paper) ---------------------------------------
    capital: float = 1_000_000.0
    risk_per_trade: float = 0.005    # 0.5% of equity risked per position
    max_positions: int = 5
    max_position_pct: float = 0.20   # max 20% of equity in one name
    daily_loss_limit: float = 0.02   # stop trading for the day at -2%
    stop_atr_mult: float = 1.0       # stop distance = mult * ATR14
    target_r: float = 2.0            # target = entry + target_r * risk
    square_off: time = time(15, 15)  # flatten intraday positions
    entry_delay_min: int = 1         # scan this many minutes after 09:15
    poll_seconds: int = 60

    max_cost_r: float = 0.25          # Narang: veto trades whose round-trip cost exceeds this many R
    weekly_loss_limit: float = 0.04  # Dolzhenko: also cap weekly / monthly losses, then take a break
    monthly_loss_limit: float = 0.08

    # --- model monitoring / retraining (QuantInsti ch.8) -----------------
    retrain_min_precision: float = 0.50   # retrain if live signal precision drops below this ...
    retrain_min_signals: int = 30         # ... measured over at least this many past signals
    retrain_loss_pct: float = 0.03        # ... or if the last 21 trading days lost more than 3% of capital

    # --- costs used in backtest / paper ---------------------------------
    cost_bps_roundtrip: float = 10.0
    slippage_bps: float = 5.0        # per side

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def scans_dir(self) -> Path:
        return self.data_dir / "scans"

    @property
    def journal_dir(self) -> Path:
        return self.data_dir / "journal"

    @property
    def model_path(self) -> Path:
        return self.data_dir / "model.joblib"

    @property
    def watchlist_path(self) -> Path:
        return self.data_dir / "watchlist.json"

    def with_params(self, params: dict) -> "Config":
        """Copy with overrides (e.g. from optimize's best_params.json); unknown keys are ignored."""
        from dataclasses import replace
        return replace(self, **{k: v for k, v in params.items() if hasattr(self, k)})

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.cache_dir, self.scans_dir, self.journal_dir):
            p.mkdir(parents=True, exist_ok=True)
