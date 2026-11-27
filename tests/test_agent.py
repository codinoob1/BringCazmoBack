"""Tests for the brain that do not need the network or the SDK."""

from core import personality
from core.agent import Agent, AgentConfig, AgentError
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
    config = AgentConfig(api_key="test-key", **overrides)
    agent = Agent(config=config, bus=bus, db=db)
    return agent


def test_defaults_match_the_spec():
    config = AgentConfig()
    assert config.model == "gemini-3.6-flash"
    assert config.history_turns == 6
    assert config.vertexai is False


def test_ask_returns_the_model_reply_and_remembers_it():
    db = FakeDb()
    agent = make_agent(db=db)
    agent._ask_gemini = lambda text: "Right here, what's up?"  # type: ignore[method-assign]

    reply = agent.ask("  hey cazmo  ")

    assert reply == "Right here, what's up?"
    assert db.saved == [("hey cazmo", reply)]


def test_ask_falls_back_in_character_when_the_brain_fails():
    agent = make_agent()

    def boom(text):
        raise AgentError("model returned no text")

    agent._ask_gemini = boom  # type: ignore[method-assign]
    reply = agent.ask("hello")

    assert reply in personality.LINES["cant_think"]


def test_failures_are_published_on_the_bus():
    bus = Bus()
    agent = make_agent(bus=bus)
    errors = []
    states = []
    replies = []
    bus.error.connect(errors.append)
    bus.state_changed.connect(states.append)
    bus.reply_text.connect(replies.append)

    agent._ask_gemini = lambda text: (_ for _ in ()).throw(AgentError("nope"))  # type: ignore[method-assign]
    agent.ask("hello")

    assert states[0] is State.THINKING
    assert errors and "nope" in errors[0]
    assert replies and replies[0] in personality.LINES["cant_think"]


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
    agent._ask_gemini = lambda text: f"reply to {text}"  # type: ignore[method-assign]

    agent.ask("one")
    agent.ask("two")
    agent.ask("three")

    assert agent._recent_history() == [("two", "reply to two"), ("three", "reply to three")]


def test_empty_input_is_ignored():
    agent = make_agent()
    assert agent.ask("   ") == ""


def test_tool_dispatch_degrades_without_a_registry():
    agent = make_agent()
    reply = agent._dispatch("open_app", {"name": "firefox"})
    assert reply in personality.LINES["tool_failed"]
