"""Listener routing and audio-helper tests.

No microphone, no torch, no Qt: the mic helpers are fed a fake block stream and
the router is exercised through ``handle_transcript``.
"""

import time

import numpy as np

from core import personality
from core.agent import BrainReply
from core.events import State
from voice.listener import (
    BLOCK,
    TurnOutcome,
    VoiceListener,
    handle_transcript,
    record_until_silence,
    rms,
    strip_wake,
    wait_for_speech,
)


def test_strip_wake_variants():
    assert strip_wake("Cazmo, I'm back") == (True, "im back")
    assert strip_wake("hey Cazmo go to sleep") == (True, "go to sleep")
    assert strip_wake("Okay Cazmo what can you do") == (True, "what can you do")
    assert strip_wake("I'm back") == (False, "im back")
    assert strip_wake("Cazmo") == (True, "")
    assert strip_wake("   ") == (False, "")


def test_strip_wake_tolerates_stt_spellings():
    for heard in ("Kazmo, I'm back", "Cosmo, I'm back", "Cersmo, I'm back", "Kesmo, I'm back"):
        assert strip_wake(heard) == (True, "im back"), heard
    # Not every short word is the wake word.
    assert strip_wake("case closed") == (False, "case closed")
    assert strip_wake("combo breaker") == (False, "combo breaker")


def test_im_back_with_wake():
    out = handle_transcript("Cazmo, I'm back")
    assert out.status == "fast_path"
    assert out.intent == "im_back"
    assert out.state == State.HAPPY
    assert out.reply in personality.LINES["im_back"]


def test_im_back_bare_is_allowed_by_default():
    out = handle_transcript("I'm back")
    assert out.intent == "im_back"
    assert out.state == State.HAPPY


def test_misheard_wake_word_still_routes():
    out = handle_transcript("Kazmo, I'm back")
    assert out.intent == "im_back"
    assert out.state == State.HAPPY


def test_sleep_phrases():
    for text in (
        "Cazmo, sleep",
        "Cazmo, go to sleep",
        "sleep",
        "sleepy",
        "Cazmo, goodnight",
    ):
        out = handle_transcript(text)
        assert out.intent == "sleep", text
        assert out.state == State.SLEEPY, text


def test_wake_only_answers_with_a_greeting():
    out = handle_transcript("Cazmo")
    assert out.intent == "wake"
    assert out.state == State.LISTENING
    assert out.reply in personality.LINES["wake"]


def test_capabilities():
    out = handle_transcript("Cazmo, what can you do")
    assert out.intent == "capabilities"
    assert out.reply in personality.LINES["capabilities"]


def test_quiet_duration():
    out = handle_transcript("Cazmo, quiet for an hour")
    assert out.intent == "quiet"
    assert out.quiet_seconds == 3600
    assert out.reply in personality.LINES["quiet_ack"]


def test_quiet_suppresses_other_replies():
    out = handle_transcript("Cazmo, what can you do", quiet_until=1000.0 + 60, now=1000.0)
    assert out.status == "quiet"
    assert out.reply is None


def test_a_new_quiet_command_breaks_through_quiet():
    out = handle_transcript("Cazmo, mute for 10 minutes", quiet_until=1000.0 + 60, now=1000.0)
    assert out.intent == "quiet"
    assert out.quiet_seconds == 600


def test_ordinary_speech_is_ignored_without_an_agent():
    out = handle_transcript("open firefox")
    assert out.status == "ignored"
    assert out.reply is None


def test_require_wake_ignores_bare_phrases():
    out = handle_transcript("I'm back", require_wake=True)
    assert out.status == "ignored"

    out = handle_transcript("Cazmo, I'm back", require_wake=True)
    assert out.intent == "im_back"


def test_agent_fallback_receives_the_stripped_query():
    class FakeAgent:
        def __init__(self):
            self.asked = []

        def ask(self, text):
            self.asked.append(text)
            return "Sure thing."

    agent = FakeAgent()
    out = handle_transcript("Cazmo, open firefox", agent=agent)
    assert out.status == "agent"
    assert out.reply == "Sure thing."
    assert out.state == State.SPEAKING
    assert agent.asked == ["open firefox"]


class RecordingAgent:
    def __init__(self, reply="Sure thing."):
        self.asked = []
        self.reply = reply

    def ask(self, text):
        self.asked.append(text)
        return self.reply


def test_agent_is_wake_gated_by_default_but_fast_paths_are_not():
    agent = RecordingAgent()

    bare = handle_transcript("open firefox", agent=agent)
    assert bare.status == "ignored"
    assert agent.asked == []

    # Fast paths still answer bare: "I'm back" does not need the wake word.
    fast = handle_transcript("I'm back", agent=agent)
    assert fast.intent == "im_back"
    assert fast.reply in personality.LINES["im_back"]

    woke = handle_transcript("Cazmo, open firefox", agent=agent)
    assert woke.status == "agent"
    assert agent.asked == ["open firefox"]


def test_followup_window_lets_a_bare_sentence_reach_the_agent():
    agent = RecordingAgent()
    out = handle_transcript("open firefox", agent=agent, woken=True)
    assert out.status == "agent"
    assert agent.asked == ["open firefox"]


def test_bare_agent_mode_can_be_enabled_for_development():
    agent = RecordingAgent()
    out = handle_transcript("open firefox", agent=agent, agent_requires_wake=False)
    assert out.status == "agent"


def test_local_switch_announcement_comes_from_the_brain_reply():
    agent = RecordingAgent(BrainReply("Local answer.", "local", True))
    out = handle_transcript("Cazmo, tell me a joke", agent=agent)
    assert out.reply == "Local answer."
    assert out.announcement in personality.LINES["local_fallback"]

    quiet_agent = RecordingAgent(BrainReply("Gemini answer.", "primary", False))
    out = handle_transcript("Cazmo, tell me a joke", agent=quiet_agent)
    assert out.announcement is None


def test_empty_input():
    assert handle_transcript("   ").status == "empty"


class FakeBus:
    def __init__(self):
        self.states = []
        self.said = []

    def set_state(self, state):
        self.states.append(state)

    def say(self, text):
        self.said.append(text)


class FakeTTS:
    available = True

    def __init__(self):
        self.spoken = []

    def speak(self, text):
        self.spoken.append(text)


def test_listener_opens_and_closes_the_followup_window():
    bus = FakeBus()
    tts = FakeTTS()
    listener = VoiceListener(bus, use_agent=False, use_tts=True)

    wake = TurnOutcome(
        "fast_path",
        text="cazmo",
        intent="wake",
        reply="I'm listening.",
        state=State.LISTENING,
    )
    listener._apply(wake, tts)
    assert listener.followup_until > time.monotonic()
    assert bus.said == ["I'm listening."]

    handled = TurnOutcome("agent", text="open firefox", reply="Sure.", state=State.SPEAKING)
    listener._apply(handled, tts)
    assert listener.followup_until == 0.0


def test_listener_speaks_the_switch_line_as_part_of_one_reply():
    bus = FakeBus()
    tts = FakeTTS()
    listener = VoiceListener(bus, use_agent=False, use_tts=True)

    announcement = personality.random_line("local_fallback")
    out = TurnOutcome(
        "agent",
        text="tell me a joke",
        reply="Local answer.",
        announcement=announcement,
        state=State.SPEAKING,
    )
    listener._apply(out, tts)

    expected = f"{announcement} Local answer."
    assert bus.said == [expected]
    assert tts.spoken == [expected]


# ------------------------------------------------------------------ audio helpers


def test_rms_levels():
    silence = np.zeros(BLOCK, dtype=np.float32)
    tone = np.full(BLOCK, 0.1, dtype=np.float32)
    assert rms(silence) == 0.0
    assert abs(rms(tone) - 0.1) < 1e-6
    assert rms(None) == 0.0


class FakeMic:
    def __init__(self, blocks):
        self.blocks = list(blocks)

    def read(self):
        return self.blocks.pop(0) if self.blocks else None


def test_wait_for_speech_includes_preroll_and_onset():
    zeros = np.zeros(BLOCK, dtype=np.float32)
    loud = np.full(BLOCK, 0.1, dtype=np.float32)
    mic = FakeMic([zeros, zeros, loud, loud, loud])
    audio = wait_for_speech(mic, threshold=0.05)
    assert audio is not None
    assert audio.size == 5 * BLOCK


def test_wait_for_speech_returns_none_at_end_of_stream():
    mic = FakeMic([np.zeros(BLOCK, dtype=np.float32)])
    assert wait_for_speech(mic, threshold=0.05) is None


def test_record_until_silence_stops_after_the_tail():
    loud = np.full(BLOCK, 0.1, dtype=np.float32)
    zeros = np.zeros(BLOCK, dtype=np.float32)
    mic = FakeMic([loud, loud, zeros, zeros, zeros, zeros])
    audio = record_until_silence(mic, threshold=0.05, tail_s=0.09)
    # 2 speech blocks + 3 silent blocks (3 x 30 ms = 90 ms tail).
    assert audio.size == 5 * BLOCK
