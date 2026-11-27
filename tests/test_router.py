"""Tests for the local fast path. No Qt, no network, no API key."""

from core import personality
from core.events import State
from core.router import normalize, route


def test_normalize_collapses_spoken_variants():
    assert normalize("I'm back!") == "im back"
    assert normalize("  Hey,   Cazmo.  ") == "hey cazmo"
    assert normalize("It\u2019s me") == "its me"
    assert normalize("") == ""


def test_every_phrase_routes_to_its_intent():
    for intent, phrases in personality_phrases().items():
        for phrase in phrases:
            result = route(phrase)
            assert result is not None, f"no route for {phrase!r}"
            assert result.intent == intent, (phrase, result.intent, intent)


def test_intent_states_are_what_the_eyes_expect():
    expected = {
        "wake": State.LISTENING,
        "im_back": State.HAPPY,
        "sleep": State.SLEEPY,
        "capabilities": State.SPEAKING,
    }
    for intent, state in expected.items():
        result = route(personality_phrases()[intent][0])
        assert result is not None
        assert result.state == state


def test_replies_come_from_personality_lines():
    for intent, phrases in personality_phrases().items():
        result = route(phrases[0])
        assert result is not None
        assert result.reply in personality.LINES[intent]


def test_im_back_is_a_fast_path():
    result = route("I'm back")
    assert result is not None
    assert result.intent == "im_back"
    assert result.state == State.HAPPY


def test_quiet_defaults_to_an_hour():
    for phrase in ("quiet", "be quiet", "mute", "shut up", "stop talking", "silence", "hush"):
        result = route(phrase)
        assert result is not None, phrase
        assert result.intent == "quiet"
        assert result.quiet_seconds == 3600
        assert result.is_quiet


def test_quiet_parses_durations():
    cases = {
        "quiet for an hour": 3600,
        "quiet for a minute": 60,
        "be quiet for 30 minutes": 1800,
        "mute for 45 seconds": 45,
        "stop talking for 2 hours": 7200,
        "silence for a day": 86400,
    }
    for phrase, seconds in cases.items():
        result = route(phrase)
        assert result is not None, phrase
        assert result.intent == "quiet"
        assert result.quiet_seconds == seconds, (phrase, result.quiet_seconds)


def test_ordinary_speech_falls_through():
    for phrase in (
        "open firefox",
        "search for a good pasta recipe",
        "hey cazmo open firefox",
        "explain what a semaphore is",
        "",
        "   ",
    ):
        assert route(phrase) is None, phrase


def test_small_stt_slips_still_match():
    assert route("im bak").intent == "im_back"
    assert route("hey cazmo are you dere").intent == "wake"


def test_bare_sleep_routes():
    for phrase in ("sleep", "sleepy"):
        result = route(phrase)
        assert result is not None, phrase
        assert result.intent == "sleep", phrase
        assert result.state == State.SLEEPY, phrase


def test_result_is_frozen():
    result = route("I'm back")
    assert result is not None
    try:
        result.intent = "other"  # type: ignore[misc]
    except Exception:
        return
    raise AssertionError("RouteResult should be immutable")


def personality_phrases() -> dict[str, tuple[str, ...]]:
    from core.router import PHRASES

    return PHRASES
