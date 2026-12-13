"""Ready-made tools: calculator (safe), web search (Tavily), file tools, clock."""
import ast
import operator
import os
from datetime import datetime
from pathlib import Path

from .tools import tool

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Only numbers and + - * / ** % // ( ) are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression such as '1234 * 5678' or '(356500 / 20.8) / 1000'."""
    result = _eval(ast.parse(expression.strip(), mode="eval").body)
    return str(result)


@tool
def get_current_time() -> str:
    """Get the current local date and time."""
    return datetime.now().strftime("%A, %d %B %Y, %H:%M:%S")


@tool
def search_web(query: str, max_results: int = 3) -> str:
    """Search the web for current information. Needs TAVILY_API_KEY in .env."""
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return "Error: web search is not set up (no TAVILY_API_KEY in .env)."
    from tavily import TavilyClient
    resp = TavilyClient(key).search(query, max_results=max_results)
    parts = [f"Title: {r['title']}\nURL: {r['url']}\nContent: {r['content']}"
             for r in resp.get("results", [])]
    return "\n\n".join(parts) or "No results."


# File tools are limited to the 'workspace' folder so the agent can't touch anything else.
WORKSPACE = Path(os.getenv("AGENT_WORKSPACE", "data/agent_workspace")).resolve()


def _safe_path(name: str) -> Path:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    p = (WORKSPACE / name).resolve()
    if WORKSPACE not in p.parents and p != WORKSPACE:
        raise ValueError("Access outside the workspace folder is not allowed")
    return p


@tool
def list_files(path: str = ".") -> str:
    """List files and folders inside the workspace folder."""
    p = _safe_path(path)
    items = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name))
    return "\n".join(f"{i.name}/" if i.is_dir() else i.name for i in items) or "(empty)"


@tool
def read_file(file_path: str) -> str:
    """Read a text file from the workspace folder."""
    return _safe_path(file_path).read_text(encoding="utf-8")[:20000]


@tool
def write_file(file_path: str, content: str) -> str:
    """Create or overwrite a text file in the workspace folder."""
    p = _safe_path(file_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {file_path}"
