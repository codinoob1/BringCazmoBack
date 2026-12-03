"""Conversation-mode routing tests (no audio, no network)."""

from core.events import State
from voice.turns import plan_turn


def test_wake_opens_conversation_mode():
    plan = plan_turn("Cazmo")
    assert plan.status == "fast_path"
    assert plan.intent == "wake"
    assert plan.woke is True
    assert plan.state == State.LISTENING


def test_bare_speech_is_ignored_until_conversation_is_active():
    plan = plan_turn("what's the weather")
    assert plan.status == "ignored"
    assert plan.query is None


def test_explicit_tool_commands_stay_bare():
    open_plan = plan_turn("open Firefox")
    assert open_plan.status == "agent"
    assert open_plan.query == "open firefox"
    assert open_plan.intent == "command"

    search_plan = plan_turn("search for pasta")
    assert search_plan.status == "agent"
    assert search_plan.query == "search for pasta"
    assert search_plan.intent == "command"


def test_multi_command_stays_bare():
    plan = plan_turn("open Firefox and search for cats")
    assert plan.status == "agent"
    assert plan.query == "open firefox and search for cats"


def test_bare_speech_reaches_the_agent_in_conversation_mode():
    plan = plan_turn("what's the weather", woken=True)
    assert plan.status == "agent"
    assert plan.query == "whats the weather"
    assert plan.woke is False


def test_wake_word_is_stripped_for_the_agent():
    plan = plan_turn("Cazmo, what's the weather", woken=False)
    assert plan.status == "agent"
    assert plan.query == "whats the weather"
    assert plan.woke is True


def test_sleep_closes_conversation_mode():
    plan = plan_turn("Cazmo, go to sleep", woken=True)
    assert plan.status == "fast_path"
    assert plan.intent == "sleep"
    assert plan.state == State.SLEEPY


def test_fast_paths_stay_bare():
    assert plan_turn("I'm back").intent == "im_back"
    assert plan_turn("what can you do").intent == "capabilities"
    assert plan_turn("quiet for ten minutes").intent == "quiet"


def test_strict_require_wake_ignores_bare_speech_even_in_conversation_mode():
    plan = plan_turn("what's the weather", woken=True, require_wake=True)
    assert plan.status == "ignored"


def test_bare_agent_mode_can_be_enabled_for_development():
    plan = plan_turn("what's the weather", agent_requires_wake=False)
    assert plan.status == "agent"


def test_missing_agent_does_not_claim_a_turn():
    plan = plan_turn("what's the weather", agent_available=False, woken=True)
    assert plan.status == "ignored"
