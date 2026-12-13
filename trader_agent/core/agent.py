"""Chapter 4: the Agent (ReAct think-act loop), with optional structured output."""
from dataclasses import dataclass
from typing import List, Optional, Type

from pydantic import BaseModel

from .llm import LlmClient, LlmRequest, LlmResponse
from .models import (ContentItem, Event, ExecutionContext, Message,
                     ToolCall, ToolResult)
from .tools import BaseTool, tool


def _strip_titles(node):
    """Pydantic adds 'title' to every property; some providers (Gemini) reject or ignore it. Remove recursively."""
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if k != "title" or not isinstance(v, str)}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


@dataclass
class AgentResult:
    output: object
    context: ExecutionContext


class Agent:
    def __init__(self, model: LlmClient, tools: Optional[List[BaseTool]] = None,
                 instructions: str = "", max_steps: int = 10, name: str = "agent",
                 output_type: Optional[Type[BaseModel]] = None):
        self.model = model
        self.instructions = instructions
        self.max_steps = max_steps
        self.name = name
        self.output_type = output_type
        self.output_tool_name: Optional[str] = None
        self.tools = self._setup_tools(tools or [])

    # ---- setup -------------------------------------------------------
    def _setup_tools(self, tools: List[BaseTool]) -> List[BaseTool]:
        tools = list(tools)
        if self.output_type is not None:
            schema_cls = self.output_type

            @tool(name="final_answer",
                  description="Return the final structured answer matching the required schema.")
            def final_answer(output: dict) -> dict:
                return schema_cls.model_validate(output)

            # Use the pydantic model's real schema so the LLM knows the exact fields
            schema = _strip_titles(schema_cls.model_json_schema())
            final_answer._tool_definition = {
                "type": "function",
                "function": {
                    "name": "final_answer",
                    "description": final_answer.description,
                    "parameters": {"type": "object",
                                   "properties": {"output": schema},
                                   "required": ["output"]},
                },
            }
            tools.append(final_answer)
            self.output_tool_name = "final_answer"
        return tools

    # ---- main entry point -------------------------------------------
    async def run(self, user_input: str, context: Optional[ExecutionContext] = None,
                  verbose: bool = False) -> AgentResult:
        context = context or ExecutionContext()
        context.final_result = None  # allows re-using a context for a chat
        context.current_step = 0
        context.add_event(Event(execution_id=context.execution_id, author="user",
                                content=[Message(role="user", content=user_input)]))

        while context.final_result is None and context.current_step < self.max_steps:
            await self.step(context, verbose)
            last = context.events[-1]
            if self._is_final_response(last):
                context.final_result = self._extract_final_result(last)

        if context.final_result is None:
            context.final_result = ("I stopped because I reached the maximum number "
                                    f"of steps ({self.max_steps}) without a final answer.")
        return AgentResult(output=context.final_result, context=context)

    # ---- one think-act cycle ----------------------------------------
    async def step(self, context: ExecutionContext, verbose: bool = False):
        request = self._prepare_llm_request(context)
        response = await self.think(request)

        if response.error_message:
            # Record the error as an assistant message so the loop ends cleanly
            response = LlmResponse(content=[Message(
                role="assistant", content=f"[LLM error] {response.error_message}")])

        context.add_event(Event(execution_id=context.execution_id,
                                author=self.name, content=response.content))
        if verbose:
            for item in response.content:
                if isinstance(item, Message):
                    print(f"  [think] {item.content}")
                elif isinstance(item, ToolCall):
                    print(f"  [act]   {item.name}({item.arguments})")

        tool_calls = [c for c in response.content if isinstance(c, ToolCall)]
        if tool_calls:
            results = await self.act(context, tool_calls)
            if verbose:
                for r in results:
                    print(f"  [obs]   {r.name} -> {str(r.content[0])[:200]}")
            context.add_event(Event(execution_id=context.execution_id,
                                    author=self.name, content=results))
        context.increment_step()

    def _prepare_llm_request(self, context: ExecutionContext) -> LlmRequest:
        flat: List[ContentItem] = []
        for event in context.events:
            flat.extend(event.content)
        if self.output_tool_name:
            tool_choice = "required"
        elif self.tools:
            tool_choice = "auto"
        else:
            tool_choice = None
        return LlmRequest(
            instructions=[self.instructions] if self.instructions else [],
            contents=flat, tools=self.tools, tool_choice=tool_choice)

    async def think(self, request: LlmRequest) -> LlmResponse:
        return await self.model.generate(request)

    async def act(self, context: ExecutionContext,
                  tool_calls: List[ToolCall]) -> List[ToolResult]:
        tools_dict = {t.name: t for t in self.tools}
        results = []
        for call in tool_calls:
            if call.name not in tools_dict:
                results.append(ToolResult(
                    tool_call_id=call.tool_call_id, name=call.name, status="error",
                    content=[f"Tool '{call.name}' not found"]))
                continue
            try:
                output = await tools_dict[call.name](context, **call.arguments)
                results.append(ToolResult(tool_call_id=call.tool_call_id, name=call.name,
                                          status="success", content=[output]))
            except Exception as e:  # the LLM sees the error and can recover
                results.append(ToolResult(tool_call_id=call.tool_call_id, name=call.name,
                                          status="error", content=[f"Error: {e}"]))
        return results

    # ---- completion helpers -----------------------------------------
    def _is_final_response(self, event: Event) -> bool:
        if self.output_tool_name:
            return any(isinstance(i, ToolResult) and i.name == self.output_tool_name
                       and i.status == "success" for i in event.content)
        has_calls = any(isinstance(c, ToolCall) for c in event.content)
        has_results = any(isinstance(c, ToolResult) for c in event.content)
        return not has_calls and not has_results

    def _extract_final_result(self, event: Event):
        if self.output_tool_name:
            for i in event.content:
                if isinstance(i, ToolResult) and i.name == self.output_tool_name \
                        and i.status == "success" and i.content:
                    return i.content[0]
        for i in event.content:
            if isinstance(i, Message) and i.role == "assistant":
                return i.content
        return ""
