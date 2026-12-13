"""Tools for the Morning Market Briefing agent (Indian markets, NSE).

Analysis only. Nothing here places trades.
"""
import csv
import math
from datetime import datetime
from pathlib import Path

from .builtin_tools import WORKSPACE, _safe_path
from .tools import tool


def fetch_history(symbol: str):
    """Download ~1 month of daily candles for an NSE symbol. Returns a list of dicts
    (oldest first) with open, high, low, close, volume. Replaced by a fake in tests."""
    import yfinance as yf  # imported lazily so tests don't need it
    ticker = symbol.upper().strip()
    if not ticker.endswith((".NS", ".BO")):
        ticker += ".NS"
    df = yf.Ticker(ticker).history(period="2mo", interval="1d", auto_adjust=False)
    rows = []
    for ts, r in df.iterrows():
        rows.append({"date": str(ts.date()), "open": float(r["Open"]), "high": float(r["High"]),
                     "low": float(r["Low"]), "close": float(r["Close"]),
                     "volume": float(r["Volume"])})
    return rows


@tool
def load_candidates(file_name: str = "candidates.csv") -> str:
    """Load today's stock symbols from the workspace folder. Accepts a CSV with a column
    named symbol/ticker/stock (e.g. exported from your gap-up scanner) or a plain .txt
    file with one symbol per line. Returns the symbols."""
    p = _safe_path(file_name)
    if not p.exists():
        return (f"File '{file_name}' not found in workspace. Put your scanner's CSV there "
                "or create watchlist.txt with one symbol per line.")
    symbols = []
    if p.suffix.lower() == ".csv":
        with p.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            cols = {c.lower().strip(): c for c in (reader.fieldnames or [])}
            key = next((cols[k] for k in ("symbol", "ticker", "stock", "name") if k in cols), None)
            if key is None:
                return f"No symbol/ticker/stock column found. Columns: {list(cols)}"
            symbols = [row[key].strip() for row in reader if row[key].strip()]
    else:
        symbols = [s.strip() for s in p.read_text(encoding="utf-8").splitlines()
                   if s.strip() and not s.startswith("#")]
    return ", ".join(symbols[:15]) or "No symbols found"


@tool
def get_gap_stats(symbol: str) -> str:
    """Get the latest gap and volume stats for one NSE symbol (e.g. 'RELIANCE'):
    previous close, latest open, gap %, day change %, volume vs 20-day average,
    and distance from the 20-day high."""
    try:
        rows = fetch_history(symbol)
    except Exception as e:
        return f"Could not fetch data for {symbol}: {e}"
    if len(rows) < 3:
        return f"Not enough data for {symbol}"
    # Drop rows with no open price (incomplete/broken candles from the free data feed)
    rows = [r for r in rows if math.isfinite(float(r["open"]))]
    if len(rows) < 3:
        return f"Not enough usable data for {symbol}"
    last, prev = rows[-1], rows[-2]
    has_close = math.isfinite(float(last["close"]))
    hist = [r for r in rows[-21:-1] if math.isfinite(float(r["volume"]))]
    avg_vol = sum(r["volume"] for r in hist) / len(hist) if hist else 0
    high20 = max(r["high"] for r in hist) if hist else float("nan")
    gap = (last["open"] - prev["close"]) / prev["close"] * 100
    vol = f"{last['volume'] / avg_vol:.2f}x 20d avg" if avg_vol and math.isfinite(float(last["volume"])) else "n/a"
    if has_close:
        day = (last["close"] - prev["close"]) / prev["close"] * 100
        tail = (f"last {last['close']:.2f} | day change {day:+.2f}% | "
                f"vs 20d high {(last['close'] / high20 - 1) * 100:+.2f}%")
    else:
        tail = "last n/a | day change n/a | vs 20d high n/a (latest price not available from data feed)"
    stale = "" if last["date"] == f"{datetime.now():%Y-%m-%d}" else f" | NOTE: data is for {last['date']}, not today"
    return (f"{symbol.upper()} | date {last['date']} | prev close {prev['close']:.2f} | "
            f"open {last['open']:.2f} | gap {gap:+.2f}% | volume {vol} | {tail}{stale}")
