"""Pure transcript routing for the voice session.

No microphone, Qt, network or threads live here. ``plan_turn`` answers one
question: given a transcript, should Cazmo ignore it, run a fast path, or send
it to the brain? Conversation mode is represented by ``woken=True``; the
session owns that flag and clears it when the user says "go to sleep".
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from core import personality, router
from core.events import State

# Whisper hears the name as Kazmo/Cosmo/Casmo/Kesmo/Cersmo... All of them share
# the shape c/k/g + vowel-ish body + "mo"; "case", "combo" and "cameo" do not.
_WAKE_SHAPE = re.compile(r"^[ckg][a-z]{1,4}mo$")
_WAKE_LEAD_INS = {"hey", "ok", "okay"}


def _looks_like_wake(token: str) -> bool:
    """Whisper rarely spells "Cazmo" the same way twice."""
    return bool(_WAKE_SHAPE.match(token))


def strip_wake(text: str) -> tuple[bool, str]:
    """Return ``(woke, remainder)`` for ``"Cazmo, I'm back"`` -> ``(True, "im back")``.

    Tolerates STT spellings such as "Kazmo", "Cosmo" and "Cersmo", and optional
    "hey"/"ok" lead-ins.
    """
    normal = router.normalize(text)
    tokens = normal.split()
    if not tokens:
        return False, normal

    index = 0
    if tokens[0] in _WAKE_LEAD_INS and len(tokens) > 1:
        index = 1
    if not _looks_like_wake(tokens[index]):
        return False, normal
    return True, " ".join(tokens[index + 1:]).strip()


@dataclass(frozen=True, slots=True)
class TurnPlan:
    """What the session should do with one transcript."""

    status: str  # "empty" | "ignored" | "quiet" | "fast_path" | "agent"
    text: str = ""
    woke: bool = False
    intent: str | None = None
    reply: str | None = None
    query: str | None = None
    state: State | None = None
    quiet_seconds: int = 0


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    """Compatibility result used by the simple ``handle_transcript`` helper."""

    status: str
    text: str = ""
    intent: str | None = None
    reply: str | None = None
    announcement: str | None = None
    state: State | None = None
    quiet_seconds: int = 0


def plan_turn(
    text: str,
    *,
    require_wake: bool = False,
    agent_requires_wake: bool = True,
    agent_available: bool = True,
    woken: bool = False,
    quiet_until: float = 0.0,
    now: float | None = None,
) -> TurnPlan:
    """Route one transcript without calling the brain.

    Fast paths stay bare: "I'm back" never needs the wake word. Explicit tool
    commands such as "open Firefox" and "search for X" are one-shot tool turns
    and also stay bare. Ordinary brain turns require the wake word unless
    ``woken`` is true (conversation mode). A strict ``require_wake`` mode
    ignores bare speech even in conversation mode.
    """
    normal = router.normalize(text)
    if not normal:
        return TurnPlan("empty")

    woke, remainder = strip_wake(text)
    effective_woken = woke or (bool(woken) and not require_wake)
    if require_wake and not effective_woken:
        return TurnPlan("ignored", text=normal, woke=woke)

    query = remainder if woke else normal
    if woke and not query:
        return TurnPlan(
            "fast_path",
            text=normal,
            woke=True,
            intent="wake",
            reply=personality.random_line("wake"),
            state=State.LISTENING,
        )

    moment = time.monotonic() if now is None else now
    result = router.route(query)

    if result is not None:
        if moment < quiet_until and not result.is_quiet:
            return TurnPlan("quiet", text=normal, woke=woke, intent=result.intent)
        return TurnPlan(
            "fast_path",
            text=normal,
            woke=woke,
            intent=result.intent,
            reply=result.reply,
            state=result.state,
            quiet_seconds=result.quiet_seconds,
        )

    if moment < quiet_until:
        return TurnPlan("quiet", text=normal, woke=woke)

    if not agent_available:
        return TurnPlan("ignored", text=normal, woke=woke)

    tool = _tool_command(query)
    if tool is not None:
        return TurnPlan(
            "agent",
            text=normal,
            woke=woke,
            intent=tool.name,
            query=query,
        )

    if agent_requires_wake and not effective_woken:
        return TurnPlan("ignored", text=normal, woke=woke)

    return TurnPlan("agent", text=normal, woke=woke, query=query)


def _tool_command(text: str):
    """Return a parsed tool command without making tools a hard dependency."""
    try:
        from tools.registry import parse_command
    except Exception:
        return None
    try:
        return parse_command(text)
    except Exception:
        return None


def handle_transcript(
    text: str,
    *,
    require_wake: bool = False,
    agent_requires_wake: bool = True,
    woken: bool | None = None,
    agent=None,
    quiet_until: float = 0.0,
    now: float | None = None,
) -> TurnOutcome:
    """Turn one transcript into an outcome using the non-streaming agent.

    Kept for the CLI and tests. The live session uses :func:`plan_turn` and
    :meth:`core.agent.Agent.stream` instead.
    """
    plan = plan_turn(
        text,
        require_wake=require_wake,
        agent_requires_wake=agent_requires_wake,
        agent_available=agent is not None,
        woken=bool(woken),
        quiet_until=quiet_until,
        now=now,
    )
    if plan.status != "agent":
        return TurnOutcome(
            plan.status,
            text=plan.text,
            intent=plan.intent,
            reply=plan.reply,
            state=plan.state,
            quiet_seconds=plan.quiet_seconds,
        )

    answer = agent.ask(plan.query)
    reply = str(getattr(answer, "text", answer) or "").strip()
    if not reply:
        return TurnOutcome("ignored", text=plan.text)
    switched = bool(getattr(answer, "switched", False))
    announcement = personality.random_line("local_fallback") if switched else None
    return TurnOutcome(
        "agent",
        text=plan.text,
        reply=reply,
        announcement=announcement,
        state=State.SPEAKING,
    )
