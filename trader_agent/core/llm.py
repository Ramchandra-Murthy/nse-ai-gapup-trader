"""Chapter 2 & 4: the LLM communication layer (LlmRequest, LlmResponse, LlmClient)."""
import json
from typing import List, Optional, Dict, Any

from pydantic import BaseModel, Field

from .models import ContentItem, Message, ToolCall, ToolResult
from .tools import BaseTool


class LlmRequest(BaseModel):
    """What we send to the LLM on one call."""
    model_config = {"arbitrary_types_allowed": True}
    instructions: List[str] = Field(default_factory=list)
    contents: List[ContentItem] = Field(default_factory=list)
    tools: List[BaseTool] = Field(default_factory=list)
    tool_choice: Optional[str] = None


class LlmResponse(BaseModel):
    """What comes back, in one standard shape."""
    content: List[ContentItem] = Field(default_factory=list)
    error_message: Optional[str] = None
    usage_metadata: Dict[str, Any] = Field(default_factory=dict)


class LlmClient:
    """Talks to any LLM provider through LiteLLM."""

    def __init__(self, model: str, **config):
        self.model = model
        self.config = config

    async def generate(self, request: LlmRequest) -> LlmResponse:
        try:
            from litellm import acompletion  # imported here so tests need no litellm
            messages = self._build_messages(request)
            tools = [t.tool_definition for t in request.tools if t.tool_definition]
            kwargs = dict(model=self.model, messages=messages, num_retries=2, **self.config)
            if tools:
                kwargs["tools"] = tools
                if request.tool_choice:
                    kwargs["tool_choice"] = request.tool_choice
            response = await acompletion(**kwargs)
            return self._parse_response(response)
        except Exception as e:  # never crash the agent on an API error
            return LlmResponse(error_message=str(e))

    def _build_messages(self, request: LlmRequest) -> List[dict]:
        messages: List[dict] = []
        for instruction in request.instructions:
            messages.append({"role": "system", "content": instruction})
        for item in request.contents:
            if isinstance(item, Message):
                messages.append({"role": item.role, "content": item.content})
            elif isinstance(item, ToolCall):
                call = {
                    "id": item.tool_call_id,
                    "type": "function",
                    "function": {"name": item.name, "arguments": json.dumps(item.arguments)},
                }
                if messages and messages[-1]["role"] == "assistant":
                    messages[-1].setdefault("tool_calls", []).append(call)
                else:
                    messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
            elif isinstance(item, ToolResult):
                messages.append({
                    "role": "tool",
                    "tool_call_id": item.tool_call_id,
                    "content": str(item.content[0]) if item.content else "",
                })
        return messages

    def _parse_response(self, response) -> LlmResponse:
        choice = response.choices[0]
        items: List[ContentItem] = []
        if choice.message.content:
            items.append(Message(role="assistant", content=choice.message.content))
        for tc in choice.message.tool_calls or []:
            items.append(ToolCall(
                tool_call_id=tc.id,
                name=tc.function.name,
                arguments=json.loads(tc.function.arguments or "{}"),
            ))
        usage = {}
        if getattr(response, "usage", None):
            usage = {"input_tokens": response.usage.prompt_tokens,
                     "output_tokens": response.usage.completion_tokens}
        return LlmResponse(content=items, usage_metadata=usage)
