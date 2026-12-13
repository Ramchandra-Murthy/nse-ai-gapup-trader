"""AI research agent for the NSE gap-up analyser.   python -m trader_agent <command>

  brief                 morning briefing from your scan, model quality, track record and edge study -> data/briefings/
  chat                  talk to the agent; it can use all analyser tools and remembers the conversation
  edge [--entry 09:45]  no-LLM test: do the model's top-N picks beat buying all liquid gap-ups? (needs snapshots)
  selftest              LIVE check on your machine: LLM tool calling + structured output, Yahoo daily/5-minute data
  paper <cmd>           ORB+VWAP paper trading: run | backfill | sweep | stats | review  (simulation only)

Setup: pip install -r requirements-agent.txt ; copy .env.example to .env and set MODEL + an API key.
Analysis only: the agent never places orders.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from nse_ai_trader.config import Config


def _load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass


async def _chat(cfg: Config, verbose: bool = True):
    from .analyser_tools import build_tools
    from .analyst import INSTRUCTIONS
    from .core import Agent, ExecutionContext, LlmClient
    chat_rules = INSTRUCTIONS.split("Follow this workflow")[0] + (
        "Answer the user's questions using the tools; use ONLY numbers returned by tools; say when data is stale "
        "or evidence is thin; never give buy/sell orders. Check model_quality before relying on any probability.")
    model = os.getenv("MODEL", "gemini/gemini-2.5-flash")
    agent = Agent(model=LlmClient(model), tools=build_tools(cfg), instructions=chat_rules, name="analyst", max_steps=15)
    ctx = ExecutionContext()
    print(f"Analyst ready (model {model}). Ask about today's scan, the model, your paper trades. 'quit' to exit.\n")
    while True:
        q = (await asyncio.to_thread(input, "You: ")).strip()
        if q.lower() in {"quit", "exit"}:
            break
        if q:
            r = await agent.run(q, context=ctx, verbose=verbose)
            print(f"\nAnalyst: {r.output}\n")


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "paper":
        _load_env()
        from .paper_cli import main as paper_main
        return paper_main(argv[1:])
    ap = argparse.ArgumentParser(prog="trader_agent", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["brief", "chat", "edge", "selftest"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--entry", default="09:45")
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--min-gap", type=float, default=0.5)
    ap.add_argument("--quiet", action="store_true", help="hide the agent's step-by-step trace")
    a = ap.parse_args(argv)
    _load_env()
    cfg = Config(data_dir=Path(a.data_dir))
    cfg.ensure_dirs()

    if a.command == "selftest":
        from .selftest import run as selftest_run
        sys.exit(selftest_run())
    if a.command == "edge":
        from nse_ai_trader.snapshot_study import load_snapshots
        from .edge import scanner_edge
        daily, summary = scanner_edge(load_snapshots(cfg), cfg, a.entry, "15:15", a.min_gap, a.top_n)
        if len(daily):
            print(daily.round(3).to_string(index=False), "\n")
        for k, v in summary.items():
            print(f"{k:>24}: {v}")
    elif a.command == "brief":
        from .analyst import make_briefing
        res = asyncio.run(make_briefing(cfg, verbose=not a.quiet))
        print("\n" + "=" * 70 + "\n" + res["markdown"] + "\n" + "=" * 70)
        if res.get("path"):
            print(f"Saved to {res['path']}")
    else:
        asyncio.run(_chat(cfg, verbose=not a.quiet))


if __name__ == "__main__":
    main()
