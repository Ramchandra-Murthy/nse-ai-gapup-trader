"""Stock universe.

Default is a Nifty-100-style list. For better breadth (more movers at the open) drop a
bigger list in data/universe.txt (one symbol per line) or run `python -m nse_ai_trader universe --fetch`
to pull the Nifty 500 constituents from niftyindices.com.

Yahoo Finance suffixes: NSE -> .NS, BSE -> .BO
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

from .config import Config

log = logging.getLogger(__name__)

_NIFTY_50 = """RELIANCE TCS HDFCBANK ICICIBANK INFY BHARTIARTL ITC SBIN LT HINDUNILVR KOTAKBANK AXISBANK
BAJFINANCE ASIANPAINT MARUTI SUNPHARMA TITAN ULTRACEMCO NESTLEIND WIPRO HCLTECH M&M NTPC POWERGRID
TATAMOTORS TATASTEEL JSWSTEEL ONGC COALINDIA ADANIENT ADANIPORTS BAJAJFINSV TECHM INDUSINDBK GRASIM
CIPLA DRREDDY EICHERMOT HEROMOTOCO BPCL APOLLOHOSP DIVISLAB BRITANNIA HINDALCO SBILIFE HDFCLIFE
TRENT SHRIRAMFIN BAJAJ-AUTO ETERNAL""".split()

_NEXT_50 = """ADANIGREEN ADANIPOWER AMBUJACEM BANKBARODA BEL BOSCHLTD CANBK CHOLAFIN DLF DABUR GAIL GODREJCP
HAVELLS HAL ICICIGI ICICIPRULI INDIGO IOC IRCTC IRFC JINDALSTEL LICI LODHA LTIM MARICO MOTHERSON
NAUKRI PFC PIDILITIND PNB RECLTD SIEMENS SRF TATAPOWER TORNTPHARM TVSMOTOR UNIONBANK VBL VEDL
ZYDUSLIFE ABB BAJAJHLDNG MAXHEALTH MUTHOOTFIN POLYCAB PERSISTENT JIOFIN DMART CGPOWER TATAELXSI""".split()

DEFAULT_SYMBOLS = _NIFTY_50 + _NEXT_50

NIFTY500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"


def to_yahoo(symbol: str, exchange: str) -> str:
    s = symbol.strip().upper()
    if s.endswith(".NS") or s.endswith(".BO"):
        return s
    return s + (".BO" if exchange.upper() == "BSE" else ".NS")


def _read_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def load_universe(cfg: Config) -> list[str]:
    """Return Yahoo tickers for the configured exchange(s)."""
    base_file = cfg.data_dir / "universe.txt"
    base = _read_lines(base_file) if base_file.exists() else DEFAULT_SYMBOLS
    ex = cfg.exchange.upper()
    if ex == "BSE":
        out = [to_yahoo(s, "BSE") for s in base]
    else:
        out = [to_yahoo(s, "NSE") for s in base]
        if ex == "BOTH":
            # BSE-only names (NSE doesn't list them): put BSE codes/symbols in data/bse_extra.txt
            extra = cfg.data_dir / "bse_extra.txt"
            if extra.exists():
                out += [to_yahoo(s, "BSE") for s in _read_lines(extra)]
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def fetch_nifty500(cfg: Config) -> list[str]:
    """Download Nifty 500 constituents and save to data/universe.txt. Returns symbols ([] on failure)."""
    import pandas as pd
    import requests

    try:
        r = requests.get(NIFTY500_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        syms = pd.read_csv(io.StringIO(r.text))["Symbol"].dropna().astype(str).tolist()
    except Exception as exc:  # network / format change
        log.warning("Could not fetch Nifty 500 list: %s", exc)
        return []
    cfg.ensure_dirs()
    (cfg.data_dir / "universe.txt").write_text("\n".join(syms) + "\n")
    return syms
