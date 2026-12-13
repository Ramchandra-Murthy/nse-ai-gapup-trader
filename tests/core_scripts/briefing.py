"""Offline test of the briefing tools + agent loop with fake market data and a fake LLM."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import asyncio
import os, tempfile
_ws = tempfile.mkdtemp(); os.environ["AGENT_WORKSPACE"] = _ws
open(os.path.join(_ws, "candidates.csv"), "w").write("symbol,score\nRELIANCE,0.61\nTCS,0.58\nINFY,0.55\n")
from trader_agent.core import Agent, LlmClient, LlmResponse, Message, ToolCall, ToolResult, ExecutionContext
from trader_agent.core import market_tools
from trader_agent.core.market_tools import get_gap_stats, load_candidates


def fake_history(symbol):
    rows = [{"date": f"2026-11-{d:02d}", "open": 100, "high": 102, "low": 99, "close": 100,
             "volume": 1000} for d in range(1, 22)]
    rows.append({"date": "2026-12-11", "open": 104, "high": 108, "low": 103, "close": 107,
                 "volume": 2500})
    return rows


market_tools.fetch_history = fake_history


class Fake(LlmClient):
    def __init__(self):
        super().__init__("fake"); self.n = 0
    async def generate(self, request):
        self.n += 1
        if self.n == 1:
            return LlmResponse(content=[ToolCall(tool_call_id="1", name="load_candidates", arguments={})])
        if self.n == 2:
            return LlmResponse(content=[ToolCall(tool_call_id="2", name="get_gap_stats", arguments={"symbol": "TCS"})])
        res = [i.content[0] for i in request.contents if isinstance(i, ToolResult)]
        return LlmResponse(content=[Message(role="assistant", content="BRIEFING: " + " || ".join(res))])


async def main():
    ctx = ExecutionContext()
    out = await get_gap_stats.execute(ctx, symbol="TCS")
    assert "gap +4.00%" in out and "2.50x" in out and "day change +7.00%" in out, out
    assert "RELIANCE, TCS, INFY" in await load_candidates.execute(ctx)
    assert "not found" in await load_candidates.execute(ctx, file_name="nope.csv")
    try:
        await load_candidates.execute(ctx, file_name="../secret.csv"); raise SystemExit("path escape!")
    except ValueError:
        pass
    # NaN close must not crash or print "nan"
    nan_rows = fake_history("X"); nan_rows[-1]["close"] = float("nan")
    market_tools.fetch_history = lambda s: nan_rows
    o = await get_gap_stats.execute(ctx, symbol="X")
    assert "nan" not in o.lower() and "day change n/a" in o, o
    market_tools.fetch_history = fake_history
    r = await Agent(model=Fake(), tools=[load_candidates, get_gap_stats], instructions="x").run("go", verbose=True)
    assert "RELIANCE, TCS, INFY" in r.output and "gap +4.00%" in r.output
    print("\nBRIEFING TESTS PASSED")

asyncio.run(main())
