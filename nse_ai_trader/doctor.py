"""`python -m nse_ai_trader doctor` - checks what works on THIS computer (internet access to Yahoo / NSE / BSE,
packages, folders) so problems are visible instead of silent."""
from __future__ import annotations

import sys
from pathlib import Path

from . import __version__
from .config import Config


def run(cfg: Config, universe: list[str]) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        out.append((name, ok, detail))

    out.append(("nse_ai_trader version", True, __version__))
    out.append(("python", sys.version_info >= (3, 10), sys.version.split()[0] + ("" if sys.version_info >= (3, 10) else " (need 3.10+)")))
    here = str(Path.cwd())
    out.append(("working folder", "system32" not in here.lower(), here + ("" if "system32" not in here.lower()
                else "  <- move the project to e.g. C:\\Users\\<you>\\nse-ai-gapup-trader (system32 is protected)")))

    def pkgs():
        import importlib
        bad, vers = [], []
        for m in ("pandas", "numpy", "sklearn", "joblib", "requests", "yfinance"):
            try:
                vers.append(f"{m} {getattr(importlib.import_module(m), '__version__', '?')}")
            except Exception:
                bad.append(m)
        return (not bad), (", ".join(vers) if not bad else "missing: " + ", ".join(bad) + " -> pip install -r requirements.txt")
    check("packages", pkgs)

    def yahoo():
        import yfinance as yf
        df = yf.download("RELIANCE.NS", period="5d", interval="1d", progress=False, auto_adjust=False)
        return len(df) > 0, f"{len(df)} daily rows, last bar {df.index[-1].date()}" if len(df) else "no data returned"
    check("Yahoo Finance: RELIANCE.NS", yahoo)

    def nse():
        from .universe import NSE_URL, _get, parse_nse_csv
        n = len(parse_nse_csv(_get(NSE_URL).text))
        return n > 500, f"{n} NSE stocks downloadable"
    check("NSE stock list download", nse)

    def bse():
        from .universe import BSE_URL, _get, parse_bse_json
        n = len(parse_bse_json(_get(BSE_URL).json()))
        return n > 500, f"{n} BSE stocks downloadable"
    check("BSE stock list download", bse)

    def folder():
        cfg.ensure_dirs()
        t = cfg.data_dir / ".write_test"
        t.write_text("ok")
        t.unlink()
        return True, str(cfg.data_dir.resolve())
    check("data folder writable", folder)

    n_bse = sum(s.endswith(".BO") for s in universe)
    out.append(("stocks that will be scanned", len(universe) > 1000,
                f"{len(universe)} ({len(universe) - n_bse} NSE, {n_bse} BSE-only)"
                + ("" if len(universe) > 1000 else "  <- only the fallback list; fix the stock list download above")))
    out.append(("trained model", cfg.model_path.exists(), "found" if cfg.model_path.exists()
                else "not found: run `python -m nse_ai_trader train` (dashboard works without it, minus AI probability)"))
    return out
