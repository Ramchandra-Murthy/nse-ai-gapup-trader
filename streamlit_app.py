"""Streamlit front-end for the scanner and the paper-trading Day-trade desk.

Run locally:   python -m pip install -r requirements.txt -r requirements-streamlit.txt
               streamlit run streamlit_app.py
It runs the same scanner in-process as `python -m nse_ai_trader dashboard` (paper trading only, no real orders).
Settings (optional environment variables): SCANNER_DATA_DIR (default data), SCANNER_EXCHANGE (BOTH|NSE|BSE),
SCANNER_REFRESH (seconds, default 30), SCANNER_DEMO=1 (offline fake data).
"""
import os

import streamlit as st

from nse_ai_trader import st_views as V
from nse_ai_trader.dashboard import all_stocks_csv
from nse_ai_trader.streamlit_support import build_state, start_background

st.set_page_config(page_title="NSE + BSE AI Scanner", layout="wide")


@st.cache_resource(show_spinner="Starting the scanner (the first run downloads price history and can take a while)...")
def get_state():
    demo = os.environ.get("SCANNER_DEMO") == "1"
    state = build_state(os.environ.get("SCANNER_DATA_DIR", "data"), os.environ.get("SCANNER_EXCHANGE", "BOTH"),
                        int(os.environ.get("SCANNER_REFRESH", "30")), synthetic=demo, demo_size=300 if demo else 0)
    start_background(state)
    return state


state = get_state()


@st.fragment(run_every=10)
def live():
    p = state.snapshot()
    st.title("NSE + BSE AI Scanner")
    st.caption(f"{p.get('market', '')} | as of {p.get('asof', '-')} | {p.get('provider', '')} | "
               f"model: {p.get('model', '-')} | cycle {p.get('cycle', 0)} ({p.get('cycle_s', '-')}s)")
    if p.get("status") == "loading":
        st.info(p.get("phase") or "loading...")
        return
    if p.get("status") == "error":
        st.error(p.get("error"))
        return
    q = p.get("quality") or {}
    if q.get("text"):
        (st.caption if q.get("level") == "ok" else st.warning)(q["text"])
    st.warning("Paper trading only: nothing here places real orders. The ORB / VWAP rules are NOT proven to make "
               "money; judge them on the paper record over 20+ days, after costs. Never chase.")

    t_desk, t_all, t_top, t_tech = st.tabs(["Day-trade desk", "All stocks", "AI top picks", "Technical scan"])
    with t_desk:
        st.markdown(f"**{V.desk_headline(p)}**")
        st.dataframe(V.desk_setups_df(p), hide_index=True)
        st.subheader("Open paper positions")
        st.dataframe(V.desk_positions_df(p), hide_index=True)
        st.subheader("Valid setups blocked today (trade limit / halt)")
        st.dataframe(V.desk_blocked_df(p), hide_index=True)
        st.subheader("Closed paper trades today")
        st.dataframe(V.desk_closed_df(p), hide_index=True)
    with t_all:
        df = V.all_stocks_df(p)
        st.download_button("Download CSV (all stocks)", all_stocks_csv(p), "all_stocks.csv", "text/csv")
        st.dataframe(df, hide_index=True)
    with t_top:
        st.caption("The AI column is weak (AUC about 0.54). Use this as a screener, not a signal.")
        st.dataframe(V.top_picks_df(p), hide_index=True)
    with t_tech:
        import pandas as pd
        st.dataframe(pd.DataFrame(p.get("technical_rows") or []), hide_index=True)


live()
