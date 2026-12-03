"""Cazmo's tool allowlist, declarations and dispatcher.

The same declarations are used by Gemini's function calling and by Ollama's
``tools`` field.  ``dispatch`` is the only place tools are executed, so the
model can never run an arbitrary shell command.  Clear voice commands are
parsed by :mod:`tools.commands` before the model chain runs.
"""

from __future__ import annotations


class ToolError(RuntimeError):
    """A tool is unknown, not implemented, or rejected its arguments."""


TOOL_DECLARATIONS: tuple[dict, ...] = (
    {
        "name": "open_app",
        "description": (
            "Open one of Cazmo's allowlisted desktop applications. "
            "Only use names from the allowlist."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Application name, for example firefox or vs code.",
                }
            },
            "required": ["name"],
        },
    },
    {
        "name": "open_url",
        "description": "Open an http or https website in the default browser.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The full web address to open.",
                }
            },
            "required": ["url"],
        },
    },
    {
        "name": "search_web",
        "description": (
            "Search the web and return result titles, snippets and URLs. "
            "Use this for current information."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query.",
                }
            },
            "required": ["query"],
        },
    },
)

#: Ollama's /api/chat expects the OpenAI-style wrapper around each declaration.
OLLAMA_TOOL_DECLARATIONS: tuple[dict, ...] = tuple(
    {"type": "function", "function": declaration}
    for declaration in TOOL_DECLARATIONS
)

_TOOL_NAMES = frozenset(item["name"] for item in TOOL_DECLARATIONS)


def dispatch(name: str, args: dict | None = None) -> str:
    """Execute one allowlisted tool and return text for the model or TTS."""
    tool = str(name or "").strip()
    if tool not in _TOOL_NAMES:
        raise ToolError(f"unknown tool: {tool or '(empty)'}")

    values = dict(args or {})
    if tool == "open_app":
        return _open_app(_arg(values, "name", "app"))
    if tool == "open_url":
        from tools import web

        return web.open_url(_arg(values, "url", "address"))
    if tool == "search_web":
        from tools import web

        return web.search_web(_arg(values, "query", "q"))

    raise ToolError(f"unknown tool: {tool}")


def is_tool_name(name: str) -> bool:
    """True when ``name`` is part of the allowlist."""
    return str(name or "").strip() in _TOOL_NAMES


def local_tool_declarations() -> list[dict]:
    """Return a fresh Ollama-compatible declaration list."""
    return [
        {"type": "function", "function": dict(declaration)}
        for declaration in TOOL_DECLARATIONS
    ]


def _open_app(name: str) -> str:
    """Call the apps module without importing it at module import time."""
    try:
        from tools import apps
    except Exception as exc:
        raise ToolError(f"the apps module is not available: {exc}") from exc

    opener = getattr(apps, "open_app", None)
    if not callable(opener):
        # Keep compatibility with an app launcher using the shorter name.
        opener = getattr(apps, "launch_app", None)
    if not callable(opener):
        raise ToolError("apps.open_app is not implemented yet")

    try:
        result = opener(name)
    except Exception as exc:
        raise ToolError(str(exc) or f"could not open {name}") from exc

    # The apps module returns a ToolResult(ok, message, reason).  Older
    # implementations may return a plain string, so support both shapes.
    if isinstance(result, str):
        return result

    ok = getattr(result, "ok", None)
    if ok is True:
        message = str(getattr(result, "message", "") or "").strip()
        return message or f"Opening {name}."

    reason = str(getattr(result, "reason", "") or "").strip().lower()
    from core import personality

    if reason == "not_allowed":
        return personality.random_line("tool_refused")
    return personality.random_line("tool_failed")


def _arg(values: dict, *names: str) -> str:
    for name in names:
        value = values.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    expected = " or ".join(names)
    raise ToolError(f"missing required argument: {expected}")
