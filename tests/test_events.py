"""Tests for the shared contract the UI already imports."""

from core.events import Bus, State


def test_state_is_string_compatible_for_the_eyes():
    # overlay.py passes State.X.value from its keymap, the bus passes State.
    assert State.IDLE == "idle"
    assert State.IDLE.value == "idle"
    assert str(State.SPEAKING) == "speaking"
    assert State("happy") is State.HAPPY


def test_bus_publishes_state():
    bus = Bus()
    received = []
    bus.state_changed.connect(received.append)

    bus.set_state(State.THINKING)
    assert bus.state is State.THINKING
    assert received == [State.THINKING]

    bus.set_state("happy")  # strings are accepted too
    assert bus.state is State.HAPPY
    assert received[-1] is State.HAPPY


def test_bus_helpers_emit_on_the_right_signals():
    bus = Bus()
    seen = {}
    bus.user_text.connect(lambda text: seen.__setitem__("heard", text))
    bus.reply_text.connect(lambda text: seen.__setitem__("said", text))
    bus.tool_invoked.connect(lambda name, args: seen.__setitem__("tool", (name, args)))
    bus.error.connect(lambda message: seen.__setitem__("error", message))

    bus.heard("hello cazmo")
    bus.say("right here")
    bus.tool_used("open_app", {"name": "firefox"})
    bus.fail("no api key")

    assert seen["heard"] == "hello cazmo"
    assert seen["said"] == "right here"
    assert seen["tool"] == ("open_app", {"name": "firefox"})
    assert seen["error"] == "no api key"


def test_state_starts_idle():
    assert Bus().state is State.IDLE
