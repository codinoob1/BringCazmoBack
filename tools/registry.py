"""Cazmo's tool allowlist, declarations and dispatcher.

The same declarations are used by Gemini's function calling and by Ollama's
``tools`` field.  ``dispatch`` is the only place tools are executed, so the
model can never run an arbitrary shell command.

``parse_command`` is a deterministic fast path for clear voice commands such as
"open Firefox" and "search for a good pasta recipe".  It lets Cazmo open apps
without waiting for a model round trip.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

log = logging.getLogger(__name__)


class ToolError(RuntimeError):
    """A tool is unknown, not implemented, or rejected its arguments."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One parsed or model-requested tool invocation."""

    name: str
    args: dict[str, str]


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

_SEARCH_RE = re.compile(
    r"^(?:search(?:\s+(?:the\s+)?web)?(?:\s+for)?|look\s+up|google)\s+(.+)$",
    re.IGNORECASE,
)
_OPEN_RE = re.compile(
    r"^(?:open|launch|start|run)\s+(?:the\s+)?(.+)$",
    re.IGNORECASE,
)
_VISIT_RE = re.compile(
    r"^(?:go\s+to|visit|browse)\s+(.+)$",
    re.IGNORECASE,
)
_WAKE_PREFIX = re.compile(r"^(?:hey\s+|ok(?:ay)?\s+)?cazmo\b[\s,]*", re.IGNORECASE)
_WS = re.compile(r"\s+")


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


def parse_command(text: str) -> ToolCall | None:
    """Parse an explicit command, or return ``None`` for ordinary speech.

    This is intentionally conservative: it only recognizes clear verbs such as
    "open", "launch", "search for" and "look up".  Everything else goes to the
    brain, where Gemini or the local model can decide what to do.
    """
    cleaned = _clean(text)
    if not cleaned:
        return None

    search = _SEARCH_RE.match(cleaned)
    if search:
        query = _strip_trailing(search.group(1))
        if query:
            return ToolCall("search_web", {"query": query})
        return None

    opened = _OPEN_RE.match(cleaned) or _VISIT_RE.match(cleaned)
    if opened:
        target = _strip_trailing(opened.group(1))
        if not target:
            return None
        if _looks_like_url(target):
            return ToolCall("open_url", {"url": target})
        return ToolCall("open_app", {"name": target})

    return None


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


def _looks_like_url(target: str) -> bool:
    lowered = target.lower()
    if lowered.startswith(("http://", "https://", "www.")):
        return True
    if any(char.isspace() for char in target):
        return False
    return "." in target or lowered.startswith("localhost")


def _strip_trailing(text: str) -> str:
    return _clean(text).rstrip(" ,.!?;:")


def _clean(text: str) -> str:
    cleaned = _WAKE_PREFIX.sub("", str(text or "").strip())
    return _WS.sub(" ", cleaned).strip()
