"""Deterministic voice commands that run before the router and the brain.

The parser understands sentences such as::

    open firefox
    open firefox and search for cats
    search cats on youtube
    open github dot com

Plain searches become ``Action("search", ...)``; the agent fetches real web
results and lets Gemini or Ollama answer. Site-specific searches open the
site's search page directly. Anything unclear returns ``None`` and falls
through to the normal router/brain flow.
"""

from __future__ import annotations

import difflib
import re
import urllib.parse
from dataclasses import dataclass

from core import personality
from tools import apps, web

SITES = {
    "youtube": "youtube.com",
    "github": "github.com",
    "gmail": "mail.google.com",
    "google": "google.com",
    "reddit": "reddit.com",
    "wikipedia": "wikipedia.org",
    "maps": "maps.google.com",
    "google maps": "maps.google.com",
    "netflix": "netflix.com",
    "twitter": "x.com",
    "linkedin": "linkedin.com",
    "chatgpt": "chatgpt.com",
    "stack overflow": "stackoverflow.com",
    "amazon": "amazon.com",
}

SEARCH_SITES = {
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "google": "https://www.google.com/search?q={q}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={q}",
    "github": "https://github.com/search?q={q}",
    "reddit": "https://www.reddit.com/search/?q={q}",
    "amazon": "https://www.amazon.com/s?k={q}",
}

BROWSER_KEYS = {"firefox"}
VAGUE = {"", "this", "these", "that", "those", "it", "something", "stuff", "for this", "for these"}

# Whisper often drops the end of "firefox".
APP_HINTS = {"fire": "firefox", "fox": "firefox", "term": "terminal"}

_VERBS = r"open|launch|start|run|go to|visit|search|google|look up|lookup|find|look for"
_SPLIT = re.compile(rf"\s*(?:,|\band then\b|\bthen\b|\band\b|\balso\b)\s+(?=(?:{_VERBS})\b)")
_OPEN = re.compile(r"^(?:open|launch|start|run|fire up|bring up|go to|visit)\s+(?:the\s+|up\s+|my\s+)?(.+)$")
_SEARCH = re.compile(
    r"^(?:search(?:\s+for|\s+up|\s+about)?|google|look\s*up|find(?:\s+me)?|look\s+for)\s*(.*)$"
)
_POLITE_LEAD = re.compile(
    r"^(?:(?:can|could|would|will) you |please |hey |ok |okay |go ahead and |"
    r"i want you to |i need you to |i want to |i would like to )+"
)
_ON_SITE = re.compile(
    r"^(.*?)\s+(?:on|in|using)\s+(youtube|google|wikipedia|github|reddit|amazon)$"
)
_DOMAIN = re.compile(r"^[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?:/\S*)?$")


@dataclass(frozen=True, slots=True)
class Action:
    """One thing the command should do."""

    kind: str  # "app", "url" or "search"
    target: str  # app key, URL, or search query
    label: str  # spoken description


@dataclass(frozen=True, slots=True)
class Parsed:
    """A parsed command sentence."""

    actions: tuple[Action, ...]
    reply: str
    needs: str | None = None


def parse(text: str) -> Parsed | None:
    """Parse a command sentence, or return ``None`` for normal speech."""
    clauses = _SPLIT.split(_normalize(text))
    actions: list[Action] = []
    needs: str | None = None

    for raw in clauses:
        clause = _POLITE_LEAD.sub("", raw.strip())
        if not clause:
            continue

        search_match = _SEARCH.match(clause)
        if search_match:
            action = _search_action(search_match.group(1))
            if action is None:
                needs = "search"
            else:
                actions.append(action)
            continue

        open_match = _OPEN.match(clause)
        if open_match is None:
            return None

        action = _resolve_target(open_match.group(1))
        if action is None:
            return None
        actions.append(action)

    if not actions and not needs:
        return None

    # Opening Firefox and a page at the same time can fight over the profile
    # lock. Opening the page alone uses the default browser anyway.
    if any(action.kind == "url" for action in actions):
        actions = [
            action
            for action in actions
            if not (action.kind == "app" and action.target in BROWSER_KEYS)
        ]

    return Parsed(tuple(actions), _compose(actions, needs), needs)


def run_actions(actions, *, app_runner=None, url_runner=None):
    """Run app and URL actions.

    Returns ``(messages, searches)``. ``searches`` are left for the agent so it
    can fetch real results and ask the model. App failures are converted to
    Cazmo's refusal/failure lines because ``apps.open_app`` never raises.
    """
    app_runner = app_runner or apps.open_app
    url_runner = url_runner or web.open_url

    messages: list[str] = []
    searches: list[Action] = []

    for action in actions:
        if action.kind == "search":
            searches.append(action)
            continue

        if action.kind == "app":
            try:
                result = app_runner(action.target)
            except Exception:
                messages.append(personality.random_line("tool_failed"))
                continue

            if getattr(result, "ok", False):
                messages.append(str(getattr(result, "message", "") or f"Opening {action.label}."))
            else:
                reason = str(getattr(result, "reason", "") or "")
                key = "tool_refused" if reason == "not_allowed" else "tool_failed"
                messages.append(personality.random_line(key))
            continue

        try:
            url_runner(action.target)
        except Exception:
            messages.append(personality.random_line("tool_failed"))
            continue

        if action.label.startswith("searching"):
            messages.append(action.label[0].upper() + action.label[1:] + ".")
        else:
            messages.append(f"Opening {action.label}.")

    return tuple(messages), tuple(searches)


def _resolve_target(text: str) -> Action | None:
    target = _clean_target(text)
    if not target:
        return None

    app = apps.normalize_app(APP_HINTS.get(target, target))
    if app is not None:
        label = apps.DISPLAY_NAMES.get(app, app)
        return Action("app", app, label)

    site = SITES.get(target)
    if site is not None:
        return Action("url", f"https://{site}", target)

    if target.startswith(("http://", "https://")):
        return Action("url", target, target)
    if target.startswith("www."):
        return Action("url", f"https://{target}", target)
    if _DOMAIN.match(target):
        return Action("url", f"https://{target}", target)

    close = difflib.get_close_matches(target, list(SITES), n=1, cutoff=0.8)
    if close:
        return _resolve_target(close[0])
    return None


def _search_action(text: str) -> Action | None:
    query = _clean_query(text)
    site = None
    match = _ON_SITE.match(query)
    if match:
        query, site = match.group(1).strip(), match.group(2)

    if query in VAGUE:
        return None

    if site is not None:
        url = SEARCH_SITES[site].format(q=urllib.parse.quote_plus(query))
        return Action("url", url, f"searching for {query} on {site}")

    return Action("search", query, f"searching for {query}")


def _clean_target(text: str) -> str:
    target = _normalize(text).strip()
    target = re.sub(r"\s+(?:please|now|for me)$", "", target)
    return target.rstrip(" ,.!?;:")


def _clean_query(text: str) -> str:
    query = _normalize(text).strip()
    query = re.sub(r"\s+(?:please|for me)$", "", query)
    return query.rstrip(" ,.!?;:")


def _normalize(text: str) -> str:
    text = (text or "").lower().replace("\u2019", "'")
    text = re.sub(r"\s+dot\s+", ".", text)
    text = re.sub(r"[,!;\"]", " ", text)
    text = re.sub(r"\.+(?=\s|$)", "", text)
    return " ".join(text.split())


def _describe(action: Action) -> str:
    if action.label.startswith("searching"):
        return action.label
    return f"opening {action.label}"


def _compose(actions: list[Action], needs: str | None) -> str:
    parts = [_describe(action) for action in actions]
    text = ""
    if parts:
        body = " and ".join(parts)
        text = body[0].upper() + body[1:] + "."
    if needs == "search":
        text = f"{text} Search for what?".strip()
    return text
