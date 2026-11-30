"""Tests for the brain that do not need the network or a live Ollama."""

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
    assert config.model == "gemini-3.8-flash"
    assert config.fallback_model == "gemini-3.6-flash"
    assert config.history_turns == 6
    assert config.timeout_s == 10.0
    assert config.thinking_budget == 0
    assert config.local_enabled is True
    assert config.vertexai is False
    assert config.gemini_cooldown_s == 60.0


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

    def fake(text, model=None):
        calls.append(model)
        if model == "gemini-3.8-flash":
            raise AgentError("503 UNAVAILABLE")
        return "fallback answer"

    agent = make_agent(fallback_model="gemini-3.6-flash", local_enabled=False)
    agent._ask_gemini = fake  # type: ignore[method-assign]

    reply = agent.ask("hello")

    assert calls == ["gemini-3.8-flash", "gemini-3.6-flash"]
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
    reply = agent._dispatch("open_app", {"name": "firefox"})
    assert reply in personality.LINES["tool_failed"]
