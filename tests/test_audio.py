"""Always-on capture tests with a fake microphone."""

import queue

import numpy as np

from voice.audio import (
    BLOCK,
    AudioCapture,
    AudioFailure,
    SpeechStarted,
    UtteranceReady,
    calibrate,
)


class FakeMic:
    def __init__(self, blocks):
        self.blocks = list(blocks)
        self.closed = False

    def read(self):
        if not self.blocks:
            return None
        item = self.blocks.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed = True


def loud():
    return np.full(BLOCK, 0.1, dtype=np.float32)


def silence():
    return np.zeros(BLOCK, dtype=np.float32)


def run_capture(blocks, **overrides):
    events = queue.Queue()
    mic = FakeMic(blocks)
    capture = AudioCapture(
        events,
        mic=mic,
        threshold=0.05,
        silence_s=overrides.pop("silence_s", 0.09),
        max_s=overrides.pop("max_s", 1.0),
        pre_roll_s=overrides.pop("pre_roll_s", 0.12),
        onset_blocks=overrides.pop("onset_blocks", 2),
        drain_s=0,
        **overrides,
    )
    capture.start()
    capture.join(timeout=2.0)
    return list(events.queue), mic


def test_capture_emits_start_then_a_complete_utterance():
    events, _ = run_capture([silence(), loud(), loud(), silence(), silence(), silence()])

    assert isinstance(events[0], SpeechStarted)
    ready = [event for event in events if isinstance(event, UtteranceReady)]
    assert len(ready) == 1
    assert ready[0].audio.size == 6 * BLOCK
    assert ready[0].duration_s > 0


def test_capture_keeps_pre_roll_before_onset():
    events, _ = run_capture([silence(), silence(), loud(), loud(), silence(), silence(), silence()])
    ready = [event for event in events if isinstance(event, UtteranceReady)]
    assert ready
    assert ready[0].audio.size >= 4 * BLOCK


def test_capture_stops_a_runaway_utterance_at_max_duration():
    events, _ = run_capture([loud()] * 10, max_s=0.09)
    ready = [event for event in events if isinstance(event, UtteranceReady)]
    assert ready
    assert ready[0].duration_s >= 0.09


def test_capture_reports_microphone_failure():
    events, _ = run_capture([RuntimeError("mic gone")])
    failures = [event for event in events if isinstance(event, AudioFailure)]
    assert failures
    assert "mic gone" in failures[0].message


def test_calibration_uses_a_higher_floor_and_scales_with_room_noise():
    class ConstantMic:
        def __init__(self, level):
            self.block = np.full(BLOCK, level, dtype=np.float32)

        def read(self):
            return self.block

    assert calibrate(ConstantMic(0.001)) == 0.015
    assert abs(calibrate(ConstantMic(0.02)) - 0.05) < 1e-6
