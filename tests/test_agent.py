"""Tests for the brain that do not need the network or a live Ollama."""

import config as config_module

from core import personality
from core.agent import Agent, AgentConfig, AgentError, BrainReply
from core.events import Bus, State


class FakeDb:
    def __init__(self, turns=None):
        self.turns = list(turns or [])
        self.saved = []

    def recent_turns(self, n):
        return self.turns[-n:]

    def add_turn(self, user_text, reply):
        self.saved.append((user_text, reply))


def make_agent(db=None, bus=None, **overrides):
    config = AgentConfig(**{"api_key": "test-key", **overrides})
    return Agent(config=config, bus=bus, db=db)


def fail(text, model=None):
    raise AgentError("model returned no text")


def test_defaults_match_the_spec():
    config = AgentConfig()
    assert config.model == config_module.DEFAULT_MODEL
    assert config.fallback_model == config_module.GEMINI_FALLBACK_MODEL
    assert config.history_turns == 6
    assert config.timeout_s == 10.0
    assert config.thinking_budget == 0
    assert config.local_enabled is True
    assert config.vertexai is False
    assert config.gemini_cooldown_s == 60.0


class FakeThinkingConfig:
    def __init__(self, thinking_budget):
        self.thinking_budget = thinking_budget


class FakeGenerateContentConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeTypes:
    ThinkingConfig = FakeThinkingConfig
    GenerateContentConfig = FakeGenerateContentConfig


def test_flash_lite_omits_the_thinking_budget():
    agent = make_agent(model="gemini-3.5-flash-lite", thinking_budget=0)

    config = agent._generation_config(
        FakeTypes,
        include_tools=False,
        model="gemini-3.5-flash-lite",
    )

    assert "thinking_config" not in config.kwargs


def test_non_lite_models_keep_thinking_budget_zero():
    agent = make_agent(model="gemini-3.6-flash", thinking_budget=0)

    config = agent._generation_config(
        FakeTypes,
        include_tools=False,
        model="gemini-3.6-flash",
    )

    assert config.kwargs["thinking_config"].thinking_budget == 0


def test_ask_returns_the_model_reply_and_remembers_it():
    db = FakeDb()
    agent = make_agent(db=db)
    agent._ask_gemini = lambda text, model=None: "Right here, what's up?"  # type: ignore[method-assign]

    reply = agent.ask("  hey cazmo  ")

    assert isinstance(reply, BrainReply)
    assert reply.text == "Right here, what's up?"
    assert reply.backend == "primary"
    assert reply.switched is False
    assert db.saved == [("hey cazmo", reply.text)]


def test_ask_falls_back_in_character_when_every_brain_fails():
    agent = make_agent(fallback_model=None, local_enabled=False)
    agent._ask_gemini = fail  # type: ignore[method-assign]

    reply = agent.ask("hello")

    assert reply.text in personality.LINES["cant_think"]
    assert reply.backend == "none"
    assert reply.switched is False


def test_failures_are_published_on_the_bus_once():
    bus = Bus()
    agent = make_agent(bus=bus, fallback_model=None, local_enabled=False)
    errors = []
    states = []
    replies = []
    bus.error.connect(errors.append)
    bus.state_changed.connect(states.append)
    bus.reply_text.connect(replies.append)

    agent._ask_gemini = fail  # type: ignore[method-assign]
    agent.ask("hello")

    assert states[0] is State.THINKING
    assert errors and "nope" not in errors[0]
    assert "AgentError" in errors[0]
    # The listener owns the single reply_text emission now; the agent must not
    # emit a duplicate.
    assert replies == []


def test_fallback_model_is_tried_when_primary_fails():
    calls = []

    agent = make_agent(fallback_model="gemini-3.6-flash", local_enabled=False)
    primary = agent.config.model

    def fake(text, model=None):
        calls.append(model)
        if model == primary:
            raise AgentError("503 UNAVAILABLE")
        return "fallback answer"

    agent._ask_gemini = fake  # type: ignore[method-assign]

    reply = agent.ask("hello")

    assert calls == [primary, "gemini-3.6-flash"]
    assert reply.text == "fallback answer"
    assert reply.backend == "fallback"
    assert reply.switched is False


def test_local_fallback_announces_once_and_resets_after_gemini():
    agent = make_agent(fallback_model=None, local_enabled=True)
    agent._ask_gemini = fail  # type: ignore[method-assign]
    agent._ask_local = lambda text: "local answer"  # type: ignore[method-assign]

    first = agent.ask("one")
    second = agent.ask("two")

    assert (first.backend, first.switched) == ("local", True)
    assert (second.backend, second.switched) == ("local", False)

    agent._ask_gemini = lambda text, model=None: "gemini is back"  # type: ignore[method-assign]
    recovered = agent.ask("three")
    assert (recovered.backend, recovered.switched) == ("primary", False)

    agent._ask_gemini = fail  # type: ignore[method-assign]
    after_outage = agent.ask("four")
    assert (after_outage.backend, after_outage.switched) == ("local", True)


def test_missing_key_uses_local_instead_of_crashing():
    agent = make_agent(api_key=None, fallback_model=None, local_enabled=True)
    agent._ask_local = lambda text: "local answer"  # type: ignore[method-assign]

    reply = agent.ask("hello")

    assert reply.text == "local answer"
    assert reply.backend == "local"


def test_history_is_loaded_from_the_database_once():
    db = FakeDb([("a", "1"), ("b", "2"), ("c", "3")])
    agent = make_agent(db=db, history_turns=2)

    assert agent._recent_history() == [("b", "2"), ("c", "3")]

    db.turns.append(("d", "4"))
    # Already loaded: later calls use the in-memory history, not a re-read.
    assert agent._recent_history() == [("b", "2"), ("c", "3")]


def test_history_is_trimmed_in_memory():
    db = FakeDb()
    agent = make_agent(db=db, history_turns=2)
    agent._ask_gemini = lambda text, model=None: f"reply to {text}"  # type: ignore[method-assign]

    agent.ask("one")
    agent.ask("two")
    agent.ask("three")

    assert agent._recent_history() == [("two", "reply to two"), ("three", "reply to three")]


def test_empty_input_is_ignored():
    agent = make_agent()
    reply = agent.ask("   ")
    assert reply.text == ""
    assert reply.backend == "none"


def test_tool_dispatch_degrades_without_a_registry():
    agent = make_agent()
    agent._load_registry = lambda: None
    reply = agent._dispatch("open_app", {"name": "firefox"})
    assert reply in personality.LINES["tool_failed"]


def test_ask_runs_an_explicit_tool_without_a_model():
    from tools import apps
    from tools.apps import ToolResult

    original_open_app = apps.open_app
    apps.open_app = lambda name: ToolResult(True, "Opening Firefox.")
    try:
        agent = Agent(
            config=AgentConfig(
                api_key="test-key",
                fallback_model=None,
                local_enabled=False,
            )
        )
        agent._ask_gemini = fail  # type: ignore[method-assign]

        reply = agent.ask("open firefox")
    finally:
        apps.open_app = original_open_app

    assert reply.text == "Opening Firefox."
    assert reply.backend == "tool"
