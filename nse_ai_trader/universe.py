"""Stock universe: ALL NSE-listed stocks plus BSE-listed stocks (BSE-only names by default), with company names.

`python -m nse_ai_trader universe --fetch` downloads the official lists (run it on your computer):
  NSE : https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv   (series EQ/BE/BZ/SM/ST)
  BSE : api.bseindia.com ListofScripData (active equity)                  -> Yahoo ticker '<scrip code>.BO'
If a download is blocked, drop the files in data/ yourself:
  data/universe.txt       NSE symbols, one per line          (or save EQUITY_L.csv as data/EQUITY_L.csv)
  data/universe_bse.txt   BSE scrip codes, one per line
Files written: universe.txt, universe_bse.txt, universe_meta.csv (ticker,name,exchange,alias).
Yahoo suffixes: NSE -> .NS, BSE -> .BO. Tickers Yahoo does not know are silently dropped at download time.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd

from .config import Config

log = logging.getLogger(__name__)
LAST_ERRORS: dict[str, str] = {}

_NIFTY_50 = """RELIANCE TCS HDFCBANK ICICIBANK INFY BHARTIARTL ITC SBIN LT HINDUNILVR KOTAKBANK AXISBANK
BAJFINANCE ASIANPAINT MARUTI SUNPHARMA TITAN ULTRACEMCO NESTLEIND WIPRO HCLTECH M&M NTPC POWERGRID
TMPV TATASTEEL JSWSTEEL ONGC COALINDIA ADANIENT ADANIPORTS BAJAJFINSV TECHM INDUSINDBK GRASIM
CIPLA DRREDDY EICHERMOT HEROMOTOCO BPCL APOLLOHOSP DIVISLAB BRITANNIA HINDALCO SBILIFE HDFCLIFE
TRENT SHRIRAMFIN BAJAJ-AUTO ETERNAL""".split()

_NEXT_50 = """ADANIGREEN ADANIPOWER AMBUJACEM BANKBARODA BEL BOSCHLTD CANBK CHOLAFIN DLF DABUR GAIL GODREJCP
HAVELLS HAL ICICIGI ICICIPRULI INDIGO IOC IRCTC IRFC JINDALSTEL LICI LODHA MARICO MOTHERSON
NAUKRI PFC PIDILITIND PNB RECLTD SIEMENS SRF TATAPOWER TORNTPHARM TVSMOTOR UNIONBANK VBL VEDL
ZYDUSLIFE ABB BAJAJHLDNG MAXHEALTH MUTHOOTFIN POLYCAB PERSISTENT JIOFIN DMART CGPOWER TATAELXSI""".split()

DEFAULT_SYMBOLS = _NIFTY_50 + _NEXT_50     # emergency fallback only
NSE_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
BSE_URL = ("https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w"
           "?Group=&Scripcode=&industry=&segment=Equity&status=Active")
NSE_SERIES = {"EQ", "BE", "BZ", "SM", "ST"}
_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
       "Accept": "*/*", "Referer": "https://www.bseindia.com/"}


def to_yahoo(symbol: str, exchange: str) -> str:
    s = symbol.strip().upper()
    if s.endswith(".NS") or s.endswith(".BO"):
        return s
    return s + (".BO" if exchange.upper() == "BSE" else ".NS")


def _read_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


# ------------------------------------------------------------------ parsing (pure, unit-tested)
def parse_nse_csv(text: str) -> list[tuple[str, str]]:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "SYMBOL" not in df:
        raise ValueError("NSE file has no SYMBOL column")
    if "SERIES" in df:
        df = df[df["SERIES"].astype(str).str.strip().str.upper().isin(NSE_SERIES)]
    name_col = next((c for c in df.columns if c.startswith("NAME")), None)
    out = []
    for _, r in df.iterrows():
        sym = str(r["SYMBOL"]).strip()
        if sym and sym.lower() != "nan":
            out.append((sym, str(r[name_col]).strip() if name_col else sym))
    return out


def parse_bse_json(obj) -> list[tuple[str, str, str]]:
    """-> [(scrip_code, scrip_id, name)]. Field names are matched case-insensitively with fallbacks."""
    rows = obj
    if isinstance(obj, dict):
        rows = next((v for v in obj.values() if isinstance(v, list)), [])
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        k = {str(a).lower(): b for a, b in r.items()}
        status = str(k.get("status", "Active")).strip().lower()
        code = str(k.get("scrip_cd") or k.get("scripcode") or k.get("scrip_code") or "").strip()
        if not code.isdigit() or status not in ("active", ""):
            continue
        sid = str(k.get("scrip_id") or k.get("scripid") or "").strip().upper()
        name = str(k.get("scrip_name") or k.get("issuer_name") or sid or code).strip()
        out.append((code, sid, name))
    return out


# ------------------------------------------------------------------ fetch + persist
def _get(url: str, **kw):
    import requests
    r = requests.get(url, headers=_UA, timeout=30, **kw)
    r.raise_for_status()
    return r


def fetch_nse(cfg: Config) -> list[tuple[str, str]]:
    try:
        rows = parse_nse_csv(_get(NSE_URL).text)
    except Exception as exc:
        LAST_ERRORS["nse"] = f"{type(exc).__name__}: {exc}"
        log.warning("Could not download the NSE list (%s).", exc)
        local = cfg.data_dir / "EQUITY_L.csv"
        if not local.exists():
            return []
        rows = parse_nse_csv(local.read_text())
    return rows


def fetch_bse(cfg: Config) -> list[tuple[str, str, str]]:
    try:
        import requests
        ses = requests.Session()
        ses.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/124.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
            "Origin": "https://www.bseindia.com", "Referer": "https://www.bseindia.com/"})
        try:
            ses.get("https://www.bseindia.com/", timeout=20)      # pick up cookies like a browser would
        except Exception:
            pass
        r = ses.get(BSE_URL, timeout=60)
        r.raise_for_status()
        return parse_bse_json(r.json())
    except Exception as exc:
        LAST_ERRORS["bse"] = f"{type(exc).__name__}: {exc}"
        log.warning("Could not download the BSE list (%s). Put BSE scrip codes in data/universe_bse.txt.", exc)
        return []


def fetch_universe(cfg: Config) -> dict:
    """Download NSE + BSE lists and write universe files. Returns counts."""
    cfg.ensure_dirs()
    nse, bse = fetch_nse(cfg), fetch_bse(cfg)
    meta = [(f"{s}.NS", n, "NSE", s) for s, n in nse] + [(f"{c}.BO", n, "BSE", sid) for c, sid, n in bse]
    if nse:
        (cfg.data_dir / "universe.txt").write_text("\n".join(s for s, _ in nse) + "\n")
    if bse:
        (cfg.data_dir / "universe_bse.txt").write_text("\n".join(c for c, _, _ in bse) + "\n")
    if meta:
        pd.DataFrame(meta, columns=["ticker", "name", "exchange", "alias"]).to_csv(
            cfg.data_dir / "universe_meta.csv", index=False)
    return {"nse": len(nse), "bse": len(bse)}


def ensure_universe(cfg: Config) -> None:
    """First run: try to download the full lists once; otherwise fall back to the built-in large caps."""
    have = (cfg.data_dir / "universe.txt").exists() or (cfg.data_dir / "EQUITY_L.csv").exists()
    if not have:
        res = fetch_universe(cfg)
        if not res["nse"]:
            print("\n" + "!" * 78)
            print("ONLY ~100 LARGE-CAP STOCKS WILL BE SCANNED: the full NSE stock list could not be downloaded.")
            print(f"  reason: {LAST_ERRORS.get('nse', 'unknown')}")
            print("  FIX: open https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv in your browser,")
            print(f"       save it as  {cfg.data_dir.resolve() / 'EQUITY_L.csv'}  and run the command again.")
            print("  Run `python -m nse_ai_trader doctor` to see exactly what is blocked.")
            print("!" * 78 + "\n")
        else:
            log.info("Universe downloaded: %s", res)
    elif not (cfg.data_dir / "universe.txt").exists():
        fetch_universe(cfg)


def load_meta(cfg: Config) -> dict[str, dict]:
    p = cfg.data_dir / "universe_meta.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype=str).fillna("")
    return {r.ticker: {"name": r.name, "exchange": r.exchange, "alias": r.alias} for r in df.itertuples()}


def load_universe(cfg: Config) -> list[str]:
    ex = cfg.exchange.upper()
    nse_file, bse_file = cfg.data_dir / "universe.txt", cfg.data_dir / "universe_bse.txt"
    nse = _read_lines(nse_file) if nse_file.exists() else DEFAULT_SYMBOLS
    nse_set = {s.upper() for s in nse}
    out: list[str] = []
    if ex in ("NSE", "BOTH"):
        out += [to_yahoo(s, "NSE") for s in nse]
    if ex in ("BSE", "BOTH"):
        if bse_file.exists():
            meta = load_meta(cfg)
            for code in _read_lines(bse_file):
                t = to_yahoo(code, "BSE")
                alias = meta.get(t, {}).get("alias", "").upper()
                if ex == "BOTH" and alias and alias in nse_set:
                    continue            # dual-listed: already covered through its NSE ticker
                out.append(t)
        elif ex == "BSE":
            out += [to_yahoo(s, "BSE") for s in nse]       # no BSE list available: same names on BSE
        extra = cfg.data_dir / "bse_extra.txt"
        if extra.exists():
            out += [to_yahoo(s, "BSE") for s in _read_lines(extra)]
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def fetch_nifty500(cfg: Config) -> list[str]:      # kept for backward compatibility
    return [s for s, _ in fetch_nse(cfg)]
