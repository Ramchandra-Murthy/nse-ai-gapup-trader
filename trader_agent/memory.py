"""Tiny persistent memory for the agent: data/agent_memory.json (a list of dated notes).
The agent reads recent notes at the start of each briefing and saves what it learned, so it can follow up
("yesterday I flagged X, here is what happened") instead of starting from zero every morning."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List

from nse_ai_trader.config import IST

MAX_NOTES = 200


def _path(data_dir) -> Path:
    return Path(data_dir) / "agent_memory.json"


def load_notes(data_dir) -> List[dict]:
    p = _path(data_dir)
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def add_note(data_dir, note: str, kind: str = "note") -> None:
    notes = load_notes(data_dir)
    notes.append({"date": datetime.now(IST).strftime("%Y-%m-%d %H:%M"), "kind": kind, "note": note.strip()[:1000]})
    p = _path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(notes[-MAX_NOTES:], indent=1, ensure_ascii=False), encoding="utf-8")


def recent_notes(data_dir, n: int = 6) -> str:
    notes = load_notes(data_dir)[-n:]
    return "\n".join(f"[{x['date']}] ({x['kind']}) {x['note']}" for x in notes) or "No notes saved yet."
