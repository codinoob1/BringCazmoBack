"""Stoppable playback tests; no real audio device is used."""

import queue
import sys
import tempfile
from pathlib import Path

from voice.playback import PlaybackEvent, SpeechPlayer, pop_sentences, split_sentences


class FakeTTS:
    can_synthesize = True

    def __init__(self):
        self.texts = []
        self.files = []

    def synthesize_to_file(self, text):
        self.texts.append(text)
        handle = tempfile.NamedTemporaryFile(
            prefix="cazmo-test-", suffix=".wav", dir="/tmp/opencode", delete=False
        )
        handle.write(b"not really a wav")
        handle.close()
        path = Path(handle.name)
        self.files.append(path)
        return path


def wait_for(events, kind, timeout=2.0):
    while True:
        event = events.get(timeout=timeout)
        if isinstance(event, PlaybackEvent) and event.kind == kind:
            return event


def test_sentence_splitting_keeps_punctuation():
    assert split_sentences("Hello. How are you? Fine!") == [
        "Hello.",
        "How are you?",
        "Fine!",
    ]


def test_streaming_buffer_only_emits_complete_sentences():
    sentences, remainder = pop_sentences("Hello. How are")
    assert sentences == ["Hello."]
    assert remainder == "How are"

    sentences, remainder = pop_sentences("Hello.")
    assert sentences == []
    assert remainder == "Hello."


def test_player_stop_kills_the_current_process_and_drains_the_queue():
    events = queue.Queue()
    tts = FakeTTS()
    player = SpeechPlayer(
        tts,
        player_cmd=[sys.executable, "-c", "import time; time.sleep(5)"],
        on_event=events.put,
    )
    player.start()
    player.enqueue("First sentence.")
    player.enqueue("Second sentence.")

    started = wait_for(events, "started")
    assert started.text == "First sentence."
    assert player.is_busy is True

    player.stop()
    wait_for(events, "idle")
    assert player.is_busy is False

    player.shutdown()
    for path in tts.files:
        try:
            path.unlink()
        except OSError:
            pass
