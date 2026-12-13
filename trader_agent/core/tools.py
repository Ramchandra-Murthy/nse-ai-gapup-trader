"""Chapter 3-4: the tool abstraction (BaseTool, FunctionTool, @tool)."""
import inspect
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional

from .models import ExecutionContext

TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def function_to_input_schema(func) -> dict:
    """Turn a Python function signature into a JSON schema the LLM understands."""
    signature = inspect.signature(func)
    properties = {}
    required = []
    for param in signature.parameters.values():
        if param.name == "context":  # hidden from the LLM
            continue
        properties[param.name] = {"type": TYPE_MAP.get(param.annotation, "string")}
        if param.default is inspect.Parameter.empty:
            required.append(param.name)
    return {"type": "object", "properties": properties, "required": required}


def format_tool_definition(name: str, description: str, parameters: dict) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


class BaseTool(ABC):
    """Every tool the agent can use follows this shape."""

    def __init__(self, name: str = None, description: str = None,
                 tool_definition: Optional[Dict[str, Any]] = None):
        self.name = name or self.__class__.__name__
        self.description = description or self.__doc__ or ""
        self._tool_definition = tool_definition

    @property
    def tool_definition(self) -> Optional[Dict[str, Any]]:
        return self._tool_definition

    @abstractmethod
    async def execute(self, context: ExecutionContext, **kwargs) -> Any:
        ...

    async def __call__(self, context: ExecutionContext, **kwargs) -> Any:
        return await self.execute(context, **kwargs)


class FunctionTool(BaseTool):
    """Wraps a plain Python function as a tool."""

    def __init__(self, func: Callable, name: str = None, description: str = None,
                 tool_definition: Optional[Dict[str, Any]] = None):
        self.func = func
        self.needs_context = "context" in inspect.signature(func).parameters
        name = name or func.__name__
        description = description or (func.__doc__ or "").strip()
        tool_definition = tool_definition or format_tool_definition(
            name, description, function_to_input_schema(func)
        )
        super().__init__(name=name, description=description, tool_definition=tool_definition)

    async def execute(self, context: ExecutionContext, **kwargs) -> Any:
        if self.needs_context:
            result = self.func(context=context, **kwargs)
        else:
            result = self.func(**kwargs)
        if inspect.iscoroutine(result):
            return await result
        return result


def tool(func: Callable = None, *, name: str = None, description: str = None):
    """Decorator: @tool or @tool(name=..., description=...)"""
    def wrap(f):
        return FunctionTool(f, name=name, description=description)
    return wrap(func) if func is not None else wrap
