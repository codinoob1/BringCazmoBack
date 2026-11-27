"""The fast path: phrases Cazmo answers locally, in well under a second.

This module is intentionally Qt-free and network-free. ``route()`` returns a
:class:`RouteResult` and the caller (the controller in ``main.py``) is the
only thing that emits on the bus. That keeps ``tests/test_router.py`` a plain
function test with no QApplication and no API key.

A ``RouteResult`` for the quiet intent carries ``quiet_seconds``; the caller
writes that to ``settings`` and silences the proactive engine. The router
never touches the database itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from core import personality
from core.events import State

#: Intents that are matched by exact (normalised) phrase.
#Wakeup words
PHRASES: dict[str, tuple[str, ...]] = {
    "im_back": (
        "im back",
        "i am back",
        "im back now",
        "im home",
        "i am home",
        "we back baby",
    ),
    "wake": (
        "hey cazmo",
        "hey cazmo are you there",
        "hey cazmo you there",
        "cazmo you there",
        "you there cazmo",
        "you there",
        "cazmo wake up",
        "wake up",
    ),
    "sleep": (
        "sleep",
        "sleepy",
        "go to sleep",
        "go to sleep cazmo",
        "goodnight",
        "good night",
        "night night",
        "sleep now",
        "cazmo sleep",
    ),
    "capabilities": (
        "what can you do",
        "what can you do cazmo",
        "what are you able to do",
    ),
}

#: State the eyes should show while each intent is handled.
_ROUTE_STATE: dict[str, State] = {
    "wake": State.LISTENING,
    "im_back": State.HAPPY,
    "sleep": State.SLEEPY,
    "quiet": State.IDLE,
    "capabilities": State.SPEAKING,
}

#: Ways of asking for silence. Any of these may be followed by a duration.
_QUIET_TRIGGERS: tuple[str, ...] = (
    "quiet",
    "be quiet",
    "quiet please",
    "mute",
    "shut up",
    "stop talking",
    "silence",
    "hush",
)

_DEFAULT_QUIET_SECONDS = 60 * 60  # "quiet for an hour" with no duration given

_DURATION = re.compile(
    r"\b(?:(\d+)|an?)\s*"
    r"(second|seconds|sec|secs|minute|minutes|min|mins|hour|hours|hr|hrs|day|days)\b"
)

_UNIT_SECONDS = {
    "second": 1,
    "sec": 1,
    "minute": 60,
    "min": 60,
    "hour": 3600,
    "hr": 3600,
    "day": 86400,
}

#: Fuzzy matches below this similarity are treated as ordinary speech.
_FUZZY_CUTOFF = 0.88

_PUNCT = re.compile(r"[^\w\s']")
_WS = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class RouteResult:
    """A locally answered turn."""

    intent: str
    reply: str
    state: State
    quiet_seconds: int = 0

    @property
    def is_quiet(self) -> bool:
        return self.intent == "quiet"


def normalize(text: str) -> str:
    """Lowercase, drop punctuation and apostrophes, collapse whitespace.

    ``"I'm back!"`` becomes ``"im back"``, and ``"Hey, Cazmo."`` becomes
    ``"hey cazmo"``, so spoken variations collapse to one phrase.
    """
    text = (text or "").lower().replace("\u2019", "'").replace("\u2018", "'")
    text = _PUNCT.sub(" ", text)
    text = text.replace("'", "")
    return _WS.sub(" ", text).strip()


def route(text: str) -> RouteResult | None:
    """Return a fast-path answer, or ``None`` to fall through to the agent."""
    norm = normalize(text)
    if not norm:
        return None

    quiet_seconds = _quiet_seconds(norm)
    if quiet_seconds is not None:
        return RouteResult(
            intent="quiet",
            reply=personality.random_line("quiet_ack"),
            state=State.IDLE,
            quiet_seconds=quiet_seconds,
        )

    intent = _match(norm)
    if intent is None:
        return None

    return RouteResult(
        intent=intent,
        reply=personality.random_line(intent),
        state=_ROUTE_STATE[intent],
    )


def _match(norm: str) -> str | None:
    """Exact phrase first, then a conservative fuzzy pass for STT slips."""
    for intent, phrases in PHRASES.items():
        if norm in phrases:
            return intent

    best_intent: str | None = None
    best_score = 0.0
    for intent, phrases in PHRASES.items():
        for phrase in phrases:
            score = SequenceMatcher(None, norm, phrase).ratio()
            if score > best_score:
                best_intent, best_score = intent, score

    return best_intent if best_score >= _FUZZY_CUTOFF else None


def _quiet_seconds(norm: str) -> int | None:
    """Return a silence duration if ``norm`` asks for quiet, else ``None``."""
    if not any(norm == trigger or norm.startswith(trigger + " ") for trigger in _QUIET_TRIGGERS):
        return None

    match = _DURATION.search(norm)
    if match is None:
        return _DEFAULT_QUIET_SECONDS

    count = 1 if match.group(1) is None else int(match.group(1))
    unit = match.group(2).rstrip("s")
    return count * _UNIT_SECONDS[unit]
