"""Session state-machine tests with fake STT, player and agent."""

import queue
import threading
import time

import numpy as np

from core import personality
from core.agent import BrainDone, BrainStart, BrainText
from core.events import State
from voice.audio import SpeechStarted, UtteranceReady
from voice.session import VoiceSession


class FakeBus:
    def __init__(self):
        self.states = []
        self.said = []
        self.heard_texts = []
        self.errors = []
        self.interruptions = []

    def set_state(self, state):
        self.states.append(state)

    def say(self, text):
        self.said.append(text)

    def heard(self, text):
        self.heard_texts.append(text)

    def fail(self, message):
        self.errors.append(message)

    def interrupt(self, reason="barge-in"):
        self.interruptions.append(reason)


class FakeSTT:
    def __init__(self, text):
        self.text = text

    def transcribe(self, audio):
        return self.text


class FakePlayer:
    def __init__(self):
        self.queued = []
        self.stops = 0
        self.is_busy = False

    def start(self):
        pass

    def enqueue(self, text):
        self.queued.append(text)

    def stop(self):
        self.stops += 1
        self.is_busy = False

    def shutdown(self):
        self.stops += 1


class FakeCapture:
    def __init__(self, events):
        self.events = events
        self.stopped = False

    def start(self):
        self.events.put(SpeechStarted(time.monotonic()))
        self.events.put(
            UtteranceReady(np.zeros(16, dtype=np.float32), 0.1, time.monotonic())
        )

    def stop(self):
        self.stopped = True

    def join(self):
        pass


class FakeAgent:
    def __init__(self, events=None):
        self.events = list(events or [])
        self.recorded = []
        self.asked = []

    def stream(self, text, *, cancel=None):
        self.asked.append(text)
        yield from self.events

    def record_turn(self, user_text, reply):
        self.recorded.append((user_text, reply))


def make_session(bus, *, stt_text="", agent=None, start_awake=False, use_agent=True):
    return VoiceSession(
        bus,
        stt=FakeSTT(stt_text),
        player=FakePlayer(),
        agent=agent,
        use_agent=use_agent,
        use_tts=False,
        start_awake=start_awake,
    )


def test_wake_turns_conversation_mode_on():
    bus = FakeBus()
    session = make_session(bus, stt_text="Cazmo")
    session._on_utterance(np.zeros(16, dtype=np.float32))

    assert session.conversation_active is True
    assert session._player.queued
    assert bus.said
    assert State.LISTENING in bus.states


def test_sleep_turns_conversation_mode_off():
    bus = FakeBus()
    session = make_session(bus, stt_text="Cazmo, go to sleep", start_awake=True)
    session._on_utterance(np.zeros(16, dtype=np.float32))

    assert session.conversation_active is False
    assert session._reply_state == State.SLEEPY
    assert bus.states[-1] == State.SLEEPY


def test_bare_speech_is_ignored_while_asleep():
    bus = FakeBus()
    session = make_session(bus, stt_text="what's the weather", use_agent=False)
    session._on_utterance(np.zeros(16, dtype=np.float32))

    assert session.conversation_active is False
    assert session._player.queued == []
    assert bus.said == []


def test_conversation_mode_streams_a_reply_to_the_player():
    bus = FakeBus()
    agent = FakeAgent(
        [
            BrainStart("primary", False),
            BrainText("Hi there."),
            BrainDone("Hi there.", "primary", False, True),
        ]
    )
    session = make_session(bus, stt_text="hello", agent=agent, start_awake=True)
    session._on_utterance(np.zeros(16, dtype=np.float32))
    session._brain_thread.join(1.0)

    while True:
        try:
            turn_id, event = session._events.get_nowait()
        except queue.Empty:
            break
        if turn_id is None or turn_id == session._active_turn:
            session._handle_event(event)

    assert agent.asked == ["hello"]
    assert "Hi there." in session._player.queued
    assert "Hi there." in bus.said
    assert bus.states[-1] == State.LISTENING


def test_streamed_text_is_split_into_sentences_for_playback():
    bus = FakeBus()
    session = make_session(bus, start_awake=True)
    session._brain_active = True

    session._on_brain_text(BrainText("Hello. How"))
    assert session._player.queued == ["Hello."]

    session._on_brain_text(BrainText(" are you? "))
    assert session._player.queued == ["Hello.", "How are you?"]


def test_brain_done_flushes_an_unpunctuated_remainder():
    bus = FakeBus()
    session = make_session(bus, start_awake=True)

    session._on_brain_text(BrainText("No punctuation yet"))
    session._on_brain_done(BrainDone("No punctuation yet", "primary", False, True))

    assert "No punctuation yet" in session._player.queued
    assert bus.said == ["No punctuation yet"]


def test_local_switch_line_is_spoken_before_the_answer():
    bus = FakeBus()
    session = make_session(bus, start_awake=True)
    session._on_brain_start(BrainStart("local", True))
    announcement = session._announcement
    assert announcement in session._player.queued

    session._on_brain_text(BrainText("Local answer."))
    session._on_brain_done(BrainDone("Local answer.", "local", True, True))

    assert announcement in bus.said[0]
    assert "Local answer." in bus.said[0]


def test_run_accepts_bare_audio_events_and_replies():
    bus = FakeBus()
    agent = FakeAgent(
        [
            BrainStart("primary", False),
            BrainText("Hi there."),
            BrainDone("Hi there.", "primary", False, True),
        ]
    )
    session = make_session(bus, stt_text="hello", agent=agent, start_awake=True)
    session._capture = FakeCapture(session._events)
    thread = threading.Thread(target=session.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 2.0
    while not bus.said and time.monotonic() < deadline:
        time.sleep(0.01)

    session.stop()
    thread.join(2.0)

    assert bus.said == ["Hi there."]
    assert bus.heard_texts == ["hello"]
    assert session._capture.stopped is True


def test_barge_in_cancels_the_turn_and_saves_the_spoken_partial():
    bus = FakeBus()
    agent = FakeAgent()
    session = make_session(bus, agent=agent, start_awake=True)
    cancel = threading.Event()
    session._brain_cancel = cancel
    session._brain_active = True
    session._active_turn = 7
    session._current_user = "tell me a joke"
    session._spoken_parts = ["Why did", "the chicken cross the road?"]
    session._reply_remembered = False

    session._interrupt()

    assert cancel.is_set()
    assert session._player.stops == 1
    assert agent.recorded == [("tell me a joke", "Why did the chicken cross the road?")]
    assert bus.interruptions == ["barge-in"]
    assert bus.states[-1] == State.LISTENING


def test_speech_started_stops_a_busy_player():
    bus = FakeBus()
    session = make_session(bus)
    session._player.is_busy = True

    session._on_speech_started()

    assert session._player.stops == 1
    assert bus.interruptions == ["barge-in"]


def test_switch_announcement_is_not_saved_as_part_of_the_partial_reply():
    bus = FakeBus()
    session = make_session(bus)
    announcement = personality.random_line("local_fallback")
    session._announcement = announcement
    session._spoken_parts = [announcement, "Local answer."]

    assert session._partial_text() == "Local answer."
