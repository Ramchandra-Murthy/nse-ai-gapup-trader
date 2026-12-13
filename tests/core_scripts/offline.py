"""Offline test: uses a fake LLM, so it needs NO internet and NO API key.
Run:  python test_offline.py
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import asyncio

from trader_agent.core import (Agent, LlmClient, LlmResponse, Message, ToolCall,
                            ToolResult)
from trader_agent.core.builtin_tools import calculator


class FakeLlm(LlmClient):
    """Plays a script: 1st call -> use calculator, 2nd call -> final answer."""

    def __init__(self):
        super().__init__(model="fake")
        self.calls = 0
        self.seen_tool_result = None

    async def generate(self, request):
        self.calls += 1
        if self.calls == 1:
            return LlmResponse(content=[ToolCall(
                tool_call_id="c1", name="calculator",
                arguments={"expression": "1234 * 5678"})])
        for item in request.contents:
            if isinstance(item, ToolResult):
                self.seen_tool_result = item.content[0]
        return LlmResponse(content=[Message(
            role="assistant", content=f"The answer is {self.seen_tool_result}")])


async def main():
    llm = FakeLlm()
    agent = Agent(model=llm, tools=[calculator], instructions="test")
    result = await agent.run("What is 1234 * 5678?", verbose=True)
    assert result.output == "The answer is 7006652", result.output
    assert llm.calls == 2
    # message conversion sanity check
    msgs = llm._build_messages(agent._prepare_llm_request(result.context))
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "tool", "assistant"], roles
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "calculator"
    # calculator safety
    try:
        await calculator.execute(result.context, expression="__import__('os')")
        raise SystemExit("calculator should have refused")
    except ValueError:
        pass
    # tool schema
    d = calculator.tool_definition["function"]
    assert d["parameters"]["required"] == ["expression"]
    print("\nALL TESTS PASSED")


asyncio.run(main())
