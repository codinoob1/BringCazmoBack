"""Streaming brain tests: events, fallback boundaries, cancellation."""

import threading

from core.agent import (
    Agent,
    AgentConfig,
    AgentError,
    BrainDone,
    BrainStart,
    BrainText,
)


class FakeDb:
    def __init__(self):
        self.saved = []

    def recent_turns(self, n):
        return []

    def add_turn(self, user_text, reply):
        self.saved.append((user_text, reply))


def make_agent(**overrides):
    config = AgentConfig(**{"api_key": "test-key", **overrides})
    return Agent(config=config, db=FakeDb())


def test_primary_stream_emits_start_text_and_done():
    agent = make_agent(fallback_model=None, local_enabled=False)
    agent._iter_gemini_text = lambda text, model, cancel=None: iter(["Hel", "lo."])

    events = list(agent.stream("hi"))

    assert isinstance(events[0], BrainStart)
    assert events[0].backend == "primary"
    assert [event.text for event in events if isinstance(event, BrainText)] == ["Hel", "lo."]
    assert isinstance(events[-1], BrainDone)
    assert events[-1].text == "Hello."
    assert events[-1].complete is True
    assert agent._db.saved == [("hi", "Hello.")]


def test_fallback_is_used_only_before_the_first_chunk():
    calls = []

    agent = make_agent(fallback_model="gemini-3.6-flash", local_enabled=False)
    primary = agent.config.model

    def fake(text, model, cancel=None):
        calls.append(model)
        if model == primary:
            raise AgentError("503")
        yield "fallback"

    agent._iter_gemini_text = fake

    events = list(agent.stream("hi"))

    assert calls == [primary, "gemini-3.6-flash"]
    assert events[0].backend == "fallback"
    assert events[-1].text == "fallback"


def test_failure_after_first_chunk_does_not_switch_mid_sentence():
    calls = []

    def fake(text, model, cancel=None):
        calls.append(model)
        yield "partial"
        raise AgentError("connection lost")

    agent = make_agent(fallback_model="gemini-3.6-flash", local_enabled=True)
    agent._iter_gemini_text = fake
    agent._iter_local_text = lambda text, cancel=None: iter(["local should not run"])

    events = list(agent.stream("hi"))

    assert calls == [agent.config.model]
    assert isinstance(events[-1], BrainDone)
    assert events[-1].complete is False
    assert events[-1].text == "partial"
    assert agent._db.saved == []


def test_local_switch_is_announced_once_and_resets_after_gemini():
    agent = make_agent(fallback_model=None, local_enabled=True)
    agent._iter_gemini_text = lambda text, model, cancel=None: (_ for _ in ()).throw(
        AgentError("down")
    )
    agent._iter_local_text = lambda text, cancel=None: iter(["local"])

    first = list(agent.stream("one"))
    second = list(agent.stream("two"))
    assert first[0].backend == "local"
    assert first[0].switched is True
    assert second[0].switched is False

    agent._iter_gemini_text = lambda text, model, cancel=None: iter(["gemini"])
    recovered = list(agent.stream("three"))
    assert recovered[0].backend == "primary"

    agent._iter_gemini_text = lambda text, model, cancel=None: (_ for _ in ()).throw(
        AgentError("down again")
    )
    after = list(agent.stream("four"))
    assert after[0].backend == "local"
    assert after[0].switched is True


def test_both_gemini_failures_start_a_cooldown():
    calls = []

    def fail(text, model, cancel=None):
        calls.append(model)
        raise AgentError("down")

    agent = make_agent(
        fallback_model="gemini-3.6-flash",
        local_enabled=True,
        gemini_cooldown_s=60.0,
    )
    agent._iter_gemini_text = fail
    agent._iter_local_text = lambda text, cancel=None: iter(["local"])

    list(agent.stream("one"))
    list(agent.stream("two"))

    # The second turn skipped both Gemini models because of the cooldown.
    assert calls == [agent.config.model, "gemini-3.6-flash"]
    assert agent._gemini_down_until > 0


def test_cancelled_stream_does_not_save_history():
    agent = make_agent(fallback_model=None, local_enabled=False)
    agent._iter_gemini_text = lambda text, model, cancel=None: iter(["never sent"])
    cancel = threading.Event()
    cancel.set()

    assert list(agent.stream("hi", cancel=cancel)) == []
    assert agent._db.saved == []


def test_record_turn_saves_a_spoken_partial():
    agent = make_agent()
    agent.record_turn("hello", "partial answer")
    assert agent._db.saved == [("hello", "partial answer")]


class FakeToolBus:
    def __init__(self):
        self.states = []
        self.tools = []
        self.errors = []

    def set_state(self, state):
        self.states.append(state)

    def tool_used(self, name, args=None):
        self.tools.append((name, dict(args or {})))

    def error(self, message):
        self.errors.append(message)


class FakeToolRegistry:
    def __init__(self, result):
        self.result = result
        self.dispatched = []

    def dispatch(self, name, args):
        self.dispatched.append((name, dict(args)))
        return self.result


def test_explicit_app_command_skips_the_model():
    from tools import apps
    from tools.apps import ToolResult

    bus = FakeToolBus()
    registry = FakeToolRegistry("should not dispatch")
    original_open_app = apps.open_app
    apps.open_app = lambda name: ToolResult(True, "Opening Firefox.")
    try:
        agent = Agent(
            config=AgentConfig(api_key="test-key", fallback_model=None, local_enabled=False),
            bus=bus,
            db=FakeDb(),
            registry=registry,
        )
        model_calls = []
        agent._iter_gemini_text = lambda *args, **kwargs: (
            model_calls.append(args) or iter(())
        )

        events = list(agent.stream("open firefox"))
    finally:
        apps.open_app = original_open_app

    assert model_calls == []
    assert isinstance(events[0], BrainStart)
    assert events[0].backend == "tool"
    assert [event.text for event in events if isinstance(event, BrainText)] == [
        "Opening Firefox."
    ]
    assert events[-1].backend == "tool"
    assert agent._db.saved == [("open firefox", "Opening Firefox.")]
    assert bus.tools == [("open_app", {"name": "firefox"})]


def test_open_and_search_runs_both_halves():
    from tools import apps
    from tools.apps import ToolResult

    bus = FakeToolBus()
    registry = FakeToolRegistry('Web results for "cats":\n1. A cat picture.')
    original_open_app = apps.open_app
    apps.open_app = lambda name: ToolResult(True, "Opening Firefox.")
    try:
        agent = Agent(
            config=AgentConfig(api_key="test-key", fallback_model=None, local_enabled=False),
            bus=bus,
            db=FakeDb(),
            registry=registry,
        )
        prompts = []

        def fake_gemini(text, model, cancel=None):
            prompts.append(text)
            yield "Here is a cat."

        agent._iter_gemini_text = fake_gemini

        events = list(agent.stream("open firefox and search for cats"))
    finally:
        apps.open_app = original_open_app

    assert "A web search tool returned these results" in prompts[0]
    assert "Already completed for the user: Opening Firefox." in prompts[0]
    assert events[-1].text == "Here is a cat."
    assert bus.tools == [
        ("open_app", {"name": "firefox"}),
        ("search_web", {"query": "cats"}),
    ]


def test_search_results_are_injected_into_the_gemini_prompt():
    bus = FakeToolBus()
    registry = FakeToolRegistry('Web results for "pasta":\n1. A recipe.')
    agent = Agent(
        config=AgentConfig(api_key="test-key", fallback_model=None, local_enabled=False),
        bus=bus,
        db=FakeDb(),
        registry=registry,
    )
    prompts = []

    def fake_gemini(text, model, cancel=None):
        prompts.append(text)
        yield "Try the recipe."

    agent._iter_gemini_text = fake_gemini

    events = list(agent.stream("search for pasta"))

    assert "A web search tool returned these results" in prompts[0]
    assert "1. A recipe." in prompts[0]
    assert events[-1].text == "Try the recipe."
    assert agent._db.saved == [("search for pasta", "Try the recipe.")]
    assert bus.tools == [("search_web", {"query": "pasta"})]


def test_search_results_are_injected_into_the_local_prompt():
    bus = FakeToolBus()
    registry = FakeToolRegistry('Web results for "pasta":\n1. A recipe.')
    agent = Agent(
        config=AgentConfig(
            api_key="test-key",
            fallback_model=None,
            local_enabled=True,
        ),
        bus=bus,
        db=FakeDb(),
        registry=registry,
    )
    agent._iter_gemini_text = lambda text, model, cancel=None: (_ for _ in ()).throw(
        AgentError("down")
    )
    prompts = []

    def fake_local(text, cancel=None):
        prompts.append(text)
        yield "Local recipe answer."

    agent._iter_local_text = fake_local

    events = list(agent.stream("search for pasta"))

    assert "A web search tool returned these results" in prompts[0]
    assert "1. A recipe." in prompts[0]
    assert events[0].backend == "local"
    assert events[-1].text == "Local recipe answer."
    assert agent._db.saved == [("search for pasta", "Local recipe answer.")]
