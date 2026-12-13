"""Live self-test: run this on YOUR computer, with your API key and internet, to check what offline tests cannot:
  1. the LLM provider accepts tool calling,
  2. it accepts the structured-output schema used by the briefing,
  3. Yahoo returns daily and 5-minute data.
    python -m trader_agent selftest
Exit code 0 only if everything passes. No orders, no files changed (except Yahoo/LLM network calls).
"""
from __future__ import annotations

import asyncio
import os
import sys

from .core import Agent, LlmClient
from .core.builtin_tools import calculator


def _line(ok: bool, name: str, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    return ok


async def _llm_checks(model: str) -> list:
    from .analyst import Briefing
    out = []
    try:
        a = Agent(model=LlmClient(model), tools=[calculator], max_steps=6,
                  instructions="Use the calculator tool for arithmetic, then answer with the number.")
        r = await a.run("What is 123 * 45? Use the calculator.")
        out.append(_line("5535" in str(r.output).replace(",", ""), "LLM tool calling (calculator)", str(r.output)[:80]))
    except Exception as e:
        out.append(_line(False, "LLM tool calling (calculator)", repr(e)[:200]))
    try:
        a = Agent(model=LlmClient(model), tools=[], max_steps=4, output_type=Briefing,
                  instructions="Fill the briefing with short made-up example text. Use confidence LOW.")
        r = await a.run("Return an example briefing.")
        out.append(_line(isinstance(r.output, Briefing), "LLM structured output (Briefing schema)",
                         "ok" if isinstance(r.output, Briefing) else str(r.output)[:200]))
    except Exception as e:
        out.append(_line(False, "LLM structured output (Briefing schema)", repr(e)[:200]))
    return out


def run() -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    model = os.getenv("MODEL", "gemini/gemini-2.5-flash")
    results = []
    key_env = {"gemini": "GEMINI_API_KEY", "gpt": "OPENAI_API_KEY", "openai": "OPENAI_API_KEY",
               "anthropic": "ANTHROPIC_API_KEY", "claude": "ANTHROPIC_API_KEY"}
    need = next((v for k, v in key_env.items() if k in model.lower()), None)
    results.append(_line(not need or bool(os.getenv(need)), f"API key present for model {model}",
                         f"set {need} in .env" if need and not os.getenv(need) else ""))
    if results[-1]:
        results += asyncio.run(_llm_checks(model))
    try:
        from .core.market_tools import fetch_history
        rows = fetch_history("RELIANCE")
        results.append(_line(len(rows) >= 20, "Yahoo daily candles (RELIANCE)", f"{len(rows)} rows"))
    except Exception as e:
        results.append(_line(False, "Yahoo daily candles (RELIANCE)", repr(e)[:200]))
    try:
        from .core.paper_trading import fetch_intraday
        c = fetch_intraday("RELIANCE")
        results.append(_line(len(c) >= 30, "Yahoo 5-minute candles (RELIANCE)",
                             f"{len(c)} candles on {c[0]['date']}" if c else "none"))
    except Exception as e:
        results.append(_line(False, "Yahoo 5-minute candles (RELIANCE)", repr(e)[:200]))
    print("\nAll checks passed." if all(results) else "\nSome checks FAILED: fix them before relying on `brief`.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(run())
