"""Persistent watchlist (JSON). Add manually or let the scanner add its flagged names."""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from .config import IST
from .data import latest_quotes


class Watchlist:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.items: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.items, indent=2))

    def add(self, symbol: str, price: float | None = None, reason: str = "manual", note: str = "") -> None:
        if symbol not in self.items:
            self.items[symbol] = {"added": datetime.now(IST).isoformat(timespec="seconds"),
                                  "price_added": price, "reason": reason, "note": note}
            self._save()

    def remove(self, symbol: str) -> bool:
        gone = self.items.pop(symbol, None) is not None
        if gone:
            self._save()
        return gone

    def auto_add(self, scan: pd.DataFrame, max_size: int = 50) -> list[str]:
        """Add the scan's flagged signals. Oldest auto-added entries are dropped past max_size."""
        added = []
        if scan is None or scan.empty or "signal" not in scan:
            return added
        for _, r in scan[scan["signal"]].iterrows():
            if r["symbol"] not in self.items:
                self.add(r["symbol"], float(r["price"]),
                         reason=f"AI scan: prob={r['prob']:.2f}, gap={r['gap_pct']:.2f}%")
                added.append(r["symbol"])
        auto = sorted((k for k, v in self.items.items() if v["reason"].startswith("AI scan")),
                      key=lambda k: self.items[k]["added"])
        for k in auto[: max(0, len(self.items) - max_size)]:
            self.items.pop(k)
        if added:
            self._save()
        return added

    def refresh_from(self, full: pd.DataFrame) -> pd.DataFrame:
        """Watchlist rows priced from an already-computed scan frame (no extra network calls)."""
        rows = []
        for s, it in self.items.items():
            r = full.loc[s] if len(full) and s in full.index else None
            last = float(r["price"]) if r is not None else None
            pa = it.get("price_added")
            rows.append({"symbol": s, "last": last, "day_%": float(r["live_pct"]) if r is not None else None,
                         "since_added_%": (last / pa - 1) * 100 if last and pa else None,
                         "added": it["added"][:10], "reason": it["reason"], "note": it.get("note", "")})
        return pd.DataFrame(rows)

    def refresh(self, provider, today: date | None = None) -> pd.DataFrame:
        today = today or datetime.now(IST).date()
        syms = list(self.items)
        q = latest_quotes(provider, syms, today)
        rows = []
        for s in syms:
            it = self.items[s]
            last = q["last"].get(s) if len(q) and s in q.index else None
            pa = it.get("price_added")
            rows.append({"symbol": s, "last": last,
                         "day_%": q["day_pct"].get(s) if last is not None else None,
                         "since_added_%": (last / pa - 1) * 100 if last and pa else None,
                         "added": it["added"][:10], "reason": it["reason"], "note": it.get("note", "")})
        return pd.DataFrame(rows)
