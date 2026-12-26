"""Pure pandas views of the dashboard payload (no Streamlit import, so they are unit-tested).
The Streamlit page in streamlit_app.py only displays what these functions return."""
from __future__ import annotations

import pandas as pd

from .dashboard import CSV_COLUMNS
from .intraday import SETUP_CSV_COLS

POSITION_COLS = [("symbol", "Symbol"), ("strategy", "Strategy"), ("qty", "Qty"), ("entry", "Entry"), ("now", "Now"),
                 ("stop", "Stop"), ("target", "Target"), ("unrealized", "Open P&L Rs (after est. costs)"),
                 ("entry_time", "Since")]
CLOSED_COLS = [("symbol", "Symbol"), ("strategy", "Strategy"), ("qty", "Qty"), ("entry", "Entry"), ("exit", "Exit"),
               ("pnl", "Net P&L Rs"), ("r_multiple", "R"), ("reason", "Reason"), ("exit_time", "Exit time")]
BLOCKED_COLS = [("symbol", "Symbol"), ("strategy", "Strategy"), ("time", "First blocked"), ("bar", "Signal candle"),
                ("entry", "Entry"), ("stop", "Stop"), ("target", "Target"), ("qty", "Qty"), ("why", "Why")]


def _frame(rows, cols: list[tuple[str, str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows or [])
    df = df.reindex(columns=[k for k, _ in cols])
    df.columns = [h for _, h in cols]
    return df


def all_stocks_df(payload: dict) -> pd.DataFrame:
    df = _frame(payload.get("all"), CSV_COLUMNS)
    return df.sort_values("live_pct_vs_prev_close", ascending=False, na_position="last").reset_index(drop=True)


def top_picks_df(payload: dict) -> pd.DataFrame:
    return pd.DataFrame(payload.get("top") or [])


def desk(payload: dict) -> dict:
    return payload.get("intraday") or {}


def desk_setups_df(payload: dict) -> pd.DataFrame:
    return _frame(desk(payload).get("setups"), SETUP_CSV_COLS)


def desk_positions_df(payload: dict) -> pd.DataFrame:
    return _frame(desk(payload).get("positions"), POSITION_COLS)


def desk_closed_df(payload: dict) -> pd.DataFrame:
    return _frame(desk(payload).get("closed"), CLOSED_COLS)


def desk_blocked_df(payload: dict) -> pd.DataFrame:
    return _frame(desk(payload).get("blocked"), BLOCKED_COLS)


def desk_headline(payload: dict) -> str:
    d = desk(payload)
    day = d.get("day") or {}
    if not day:
        return d.get("status", "Day-trade desk not started yet")
    return (f"Today: net Rs {day.get('net')} after est. costs (realised {day.get('realized')}, open "
            f"{day.get('unrealized')}) - trades {day.get('trades_taken')}/{d.get('limits', {}).get('max_trades_per_day', 2)}")
