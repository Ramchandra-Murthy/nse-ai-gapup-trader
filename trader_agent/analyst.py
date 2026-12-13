"""The smart layer: a research analyst agent on top of your analyser.

What makes it more than a chatbot with tools:
  1. It follows a fixed research workflow (memory -> model quality -> scan -> breadth -> track record -> edge study).
  2. Structured output: the answer must fit the `Briefing` schema (no free-form rambling).
  3. Hard model-quality gate IN CODE: if the hold-out AUC is weak/unknown, confidence is forced to LOW, whatever
     the LLM wrote.
  4. Grounding check + reflection: every number in the answer must appear in a tool output; otherwise the agent is
     sent back to fix or remove it (up to `max_fixes` times), and anything still ungrounded is flagged.
  5. Memory: it saves what it flagged, and reads past notes next time.
Analysis only: it never places orders.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field

from nse_ai_trader.config import IST, Config

from . import memory
from .analyser_tools import build_tools, model_auc
from .core import Agent, ExecutionContext, LlmClient, ToolCall, ToolResult
from .grounding import ungrounded_numbers

WEAK_AUC = 0.55

INSTRUCTIONS = """You are a careful pre-market research analyst for Indian equities (NSE/BSE), working on top of the user's own gap-up scanner. You analyse; you never tell the user to buy or sell and you never give price targets.

Follow this workflow, calling tools (several at once is fine):
1. recall_notes: what did you flag before?
2. model_quality: how reliable is the model probability? (weak/unknown means treat 'prob' as a screening aid only)
3. latest_scan and market_snapshot: today's candidates and market breadth. If a tool says the data is STALE or from an earlier day, say so.
4. signal_track_record and recorded_days: has the scanner actually worked, and how much evidence exists?
5. scanner_edge_study: do top-prob picks beat just buying all liquid gap-ups? Only claim an edge if the verdict says so (>= 20 days and t-stat > 2).
6. For the 2-3 most interesting picks: get_gap_stats, and search_web for news (skip politely if search is not set up).
7. final_answer with the briefing (your flagged symbols are saved to memory automatically).

Hard rules:
- Use ONLY numbers that tools returned. Never estimate, extrapolate or recall prices from memory. If a number is not available write 'n/a'.
- Be honest about evidence: with few recorded days, say it is anecdotal. If the model is weak, say the picks are a watchlist, not signals.
- picks: strings formatted 'SYMBOL | why it is interesting (gap, volume, news) | what could go wrong'.
- Keep it short and plain."""


class Briefing(BaseModel):
    headline: str = Field(description="One sentence: the market mood and how much to trust the scanner today.")
    model_confidence: str = Field(description="LOW, MEDIUM or HIGH confidence in today's scanner output.")
    picks: List[str] = Field(description="Up to 5 strings 'SYMBOL | why interesting | what could go wrong'.")
    data_quality: List[str] = Field(description="Stale data, missing tools, tiny samples, anything limiting trust.")
    risks: List[str] = Field(description="Main risks and cautions for today (analysis, not orders).")
    lessons: List[str] = Field(description="What the evidence so far says about the scanner itself.")


def render(b: Briefing, extras: List[str]) -> str:
    def bullets(xs): return "\n".join(f"- {x}" for x in xs) or "- n/a"
    out = [f"# Morning briefing {datetime.now(IST):%Y-%m-%d %H:%M} IST", "", f"**{b.headline}**", "",
           f"Confidence: **{b.model_confidence}**", "", "## Picks to watch", bullets(b.picks), "",
           "## Data quality", bullets(b.data_quality), "", "## Risks", bullets(b.risks), "",
           "## What the evidence says about the scanner", bullets(b.lessons)]
    if extras:
        out += ["", "## Automatic checks", bullets(extras)]
    out += ["", "_Analysis only, not financial advice. Nothing here is an order._"]
    return "\n".join(out)


def _evidence(ctx: ExecutionContext) -> List[str]:
    ev = []
    for event in ctx.events:
        for item in event.content:
            if isinstance(item, ToolResult) and item.name != "final_answer":
                ev.extend(str(c) for c in item.content)
    return ev


def _allowed(ctx: ExecutionContext, request: str) -> List[str]:
    """Texts whose numbers are legitimate without being measurements: the user's request and tool arguments."""
    out = [request]
    for event in ctx.events:
        for item in event.content:
            if isinstance(item, ToolCall) and item.name != "final_answer":
                out.append(json.dumps(item.arguments))
    return out


CRITICAL_TOOLS = {"model_quality", "latest_scan"}


def failed_tools(ctx: ExecutionContext) -> List[tuple]:
    """(tool name, message) for every tool call that raised an error (excluding final_answer validation retries)."""
    out = []
    for event in ctx.events:
        for item in event.content:
            if isinstance(item, ToolResult) and item.status == "error" and item.name != "final_answer":
                out.append((item.name, str(item.content[0])[:160] if item.content else ""))
    return out


def apply_policy(b: Briefing, auc: Optional[float], failures: Optional[List[tuple]] = None) -> List[str]:
    """Deterministic guardrails applied AFTER the LLM answered. Returns notes to show in the report."""
    notes = []
    if failures:
        notes.append("Tool calls that FAILED during this briefing (the evidence may be incomplete): " +
                     "; ".join(f"{n}: {m}" for n, m in failures))
        if any(n in CRITICAL_TOOLS for n, _ in failures):
            b.model_confidence = "LOW"
            notes.append("A critical tool failed, so confidence is forced to LOW.")
    if auc is None:
        notes.append("Model hold-out AUC is unknown (no trained model, or not measured): confidence forced to LOW.")
        b.model_confidence = "LOW"
    elif auc < WEAK_AUC:
        notes.append(f"Model hold-out AUC is {auc:.3f}, below {WEAK_AUC}: confidence forced to LOW. "
                     "Treat the picks as a screening list, not signals.")
        b.model_confidence = "LOW"
    else:
        b.model_confidence = b.model_confidence.strip().upper() if b.model_confidence.strip().upper() in (
            "LOW", "MEDIUM", "HIGH") else "LOW"
    return notes


async def make_briefing(cfg: Config, model_name: Optional[str] = None, request: str = "Prepare today's briefing.",
                        verbose: bool = False, max_fixes: int = 2, llm: Optional[LlmClient] = None) -> dict:
    llm = llm or LlmClient(model_name or os.getenv("MODEL", "gemini/gemini-2.5-flash"))
    agent = Agent(model=llm, tools=build_tools(cfg), instructions=INSTRUCTIONS, name="analyst",
                  max_steps=25, output_type=Briefing)
    ctx = ExecutionContext()
    result = await agent.run(request, context=ctx, verbose=verbose)
    fixes = 0
    while isinstance(result.output, Briefing) and fixes < max_fixes:
        bad = ungrounded_numbers(json.dumps(result.output.model_dump(), ensure_ascii=False), _evidence(ctx),
                                 _allowed(ctx, request))
        if not bad:
            break
        fixes += 1
        result = await agent.run(
            "GROUNDING CHECK FAILED. These numbers in your briefing do not appear in any tool output: "
            f"{', '.join(bad)}. Re-check with tools, or replace them with 'n/a'. Then submit a corrected final_answer.",
            context=ctx, verbose=verbose)
    if not isinstance(result.output, Briefing):
        text = f"# Briefing failed\n\nThe agent did not produce a briefing: {result.output}"
        return {"markdown": text, "briefing": None, "ungrounded": [], "fixes": fixes}
    b = result.output
    still_bad = ungrounded_numbers(json.dumps(b.model_dump(), ensure_ascii=False), _evidence(ctx),
                                   _allowed(ctx, request))
    extras = apply_policy(b, model_auc(cfg), failed_tools(ctx))
    if still_bad:
        extras.append("Numbers NOT found in any tool output (verify before relying on them): " + ", ".join(still_bad))
    elif fixes:
        extras.append(f"Grounding check passed after {fixes} correction round(s).")
    else:
        extras.append("Grounding check passed: every number comes from a tool output.")
    md = render(b, extras)
    out_dir = cfg.data_dir / "briefings"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{datetime.now(IST):%Y-%m-%d}.md"
    path.write_text(md, encoding="utf-8")
    memory.add_note(cfg.data_dir, f"Briefing: {b.headline} | picks: " + "; ".join(p.split('|')[0].strip() for p in b.picks),
                    kind="briefing")
    return {"markdown": md, "briefing": b, "ungrounded": still_bad, "fixes": fixes, "path": str(path)}
