"""Microphone capture, endpointing and the always-on barge-in detector.

The listener used to own all of this inline. It now lives here so the audio
thread has one job: keep reading the microphone, detect speech, and hand a
finished utterance to the session. It never touches Qt, the brain or TTS.

``AudioCapture`` is the important class. It runs continuously, including while
Cazmo is speaking, keeps a pre-roll ring buffer, and emits ``SpeechStarted``
as soon as the user begins talking. That event is what lets the session stop
playback and cancel the current brain request.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("cazmo.audio")

SAMPLE_RATE = 16000
BLOCK = 480  # 30 ms at 16 kHz
DEFAULT_THRESHOLD = 0.008
NOISE_FACTOR = 2.5
MIN_UTTERANCE_S = 0.02


class AudioError(RuntimeError):
    """The microphone could not be opened or read."""


@dataclass(frozen=True, slots=True)
class SpeechStarted:
    """The user has started speaking; the session may interrupt playback."""

    at: float


@dataclass(frozen=True, slots=True)
class UtteranceReady:
    """One complete user utterance, including the pre-roll."""

    audio: np.ndarray
    duration_s: float
    at: float


@dataclass(frozen=True, slots=True)
class AudioFailure:
    """The capture thread could not continue."""

    message: str


# --------------------------------------------------------------------- capture


def _record_commands(target: str | None = None) -> list[list[str]]:
    """Every way we know to capture 16 kHz mono s16 on this OS, best first."""
    target = target or os.getenv("CAZMO_MIC_TARGET") #default mic setting
    commands: list[list[str]] = []

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        tail = ["-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
        source = target or "default"
        commands.append([ffmpeg, "-nostdin", "-v", "error", "-f", "pulse", "-i", source, *tail])
        commands.append([ffmpeg, "-nostdin", "-v", "error", "-f", "alsa", "-i", source, *tail])

    pw = shutil.which("pw-record")
    if pw:
        cmd = [pw, "--raw", "--format", "s16", "--rate", str(SAMPLE_RATE), "--channels", "1"]
        if target:
            cmd += ["--target", target]
        commands.append(cmd + ["-"])

    arecord = shutil.which("arecord")
    if arecord:
        commands.append([
            arecord, "-q", "-t", "raw", "-f", "S16_LE",
            "-r", str(SAMPLE_RATE), "-c", "1",
        ])

    if not commands:
        raise AudioError("no microphone backend: install ffmpeg, PipeWire (pw-record) or ALSA (arecord)")
    return commands


def _read_exact(stream, count: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class MicStream:
    """A blocking stream of 30 ms float32 blocks from the default source."""

    def __init__(self, target: str | None = None) -> None:
        self._proc = None
        for command in _record_commands(target):
            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            time.sleep(0.15)
            if proc.poll() is None:
                self._proc = proc
                break
        if self._proc is None:
            raise AudioError(
                "could not start a recorder; check `wpctl status` for an input source"
            )

    def read(self) -> np.ndarray | None:
        raw = _read_exact(self._proc.stdout, BLOCK * 2)
        if raw is None:
            return None
        block = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        # This ALSA source carries a DC bias; remove it per block so the RMS
        # gate measures speech instead of a constant offset.
        block -= float(block.mean())
        return block

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
        try:
            self._proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self._proc.kill()

    def __enter__(self) -> "MicStream":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def rms(block: np.ndarray | None) -> float:
    """Root-mean-square level of a float32 block."""
    if block is None or block.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))


def drain(mic: MicStream, seconds: float = 0.4) -> None:
    """Discard the source's wake-up gap (silence plus a startup click)."""
    for _ in range(max(0, int(seconds * SAMPLE_RATE / BLOCK))):
        if mic.read() is None:
            return


def calibrate(mic: MicStream, seconds: float = 0.6) -> float:
    """Measure the room, then return a speech threshold."""
    drain(mic)
    count = max(1, int(seconds * SAMPLE_RATE / BLOCK))
    levels = []
    for _ in range(count):
        block = mic.read()
        if block is None:
            break
        levels.append(rms(block))
    noise = float(np.median(levels)) if levels else 0.0
    threshold = max(noise * NOISE_FACTOR, DEFAULT_THRESHOLD)
    log.info("noise floor %.4f -> speech threshold %.4f", noise, threshold)
    return threshold


def wait_for_speech(
    mic: MicStream,
    threshold: float,
    stop: threading.Event | None = None,
    preroll_blocks: int = 20,
    onset_blocks: int = 3,
) -> np.ndarray | None:
    """Block until speech starts; return the pre-roll plus the onset."""
    ring: deque[np.ndarray] = deque(maxlen=preroll_blocks)
    above = 0
    while stop is None or not stop.is_set():
        block = mic.read()
        if block is None:
            return None
        ring.append(block)
        if rms(block) >= threshold:
            above += 1
            if above >= onset_blocks:
                return np.concatenate(list(ring))
        else:
            above = 0
    return None


def record_until_silence(
    mic: MicStream,
    threshold: float,
    stop: threading.Event | None = None,
    tail_s: float = 1.0,
    max_s: float = 30.0,
    preroll: np.ndarray | None = None,
) -> np.ndarray:
    """Keep recording until ``tail_s`` of silence or ``max_s`` of speech."""
    block_s = BLOCK / SAMPLE_RATE
    frames: list[np.ndarray] = [preroll] if preroll is not None else []
    total = 0.0
    silent = 0.0
    while total < max_s and (stop is None or not stop.is_set()):
        block = mic.read()
        if block is None:
            break
        frames.append(block)
        total += block_s
        if rms(block) < threshold:
            silent += block_s
        else:
            silent = 0.0
        if silent >= tail_s:
            break
    if not frames:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(frames)


# ------------------------------------------------------------------- capture thread


class AudioCapture:
    """Always-on capture thread with VAD, pre-roll and utterance events.

    The thread emits three kinds of objects on ``events``:

    * :class:`SpeechStarted` -- as soon as onset is confirmed.
    * :class:`UtteranceReady` -- after the silence tail or maximum duration.
    * :class:`AudioFailure` -- if the microphone dies.

    The session can therefore stop TTS immediately on ``SpeechStarted`` while
    the capture thread keeps recording the rest of the utterance.
    """

    def __init__(
        self,
        events: queue.Queue,
        *,
        mic=None,
        threshold: float | None = None,
        mic_target: str | None = None,
        silence_s: float = 1.0,
        max_s: float = 30.0,
        pre_roll_s: float = 0.6,
        onset_blocks: int = 3,
        drain_s: float = 0.4,
    ) -> None:
        self.events = events
        self._mic = mic
        self.threshold = threshold
        self.mic_target = mic_target
        self.silence_s = float(silence_s)
        self.max_s = float(max_s)
        self.pre_roll_s = float(pre_roll_s)
        self.onset_blocks = max(1, int(onset_blocks))
        self.drain_s = max(0.0, float(drain_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self.run, name="cazmo-audio", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float | None = 2.0) -> None:
        if self._thread:
            self._thread.join(timeout=timeout)

    def run(self) -> None:
        mic = self._mic
        created = mic is None
        try:
            if mic is None:
                mic = MicStream(self.mic_target)

            threshold = self.threshold
            if threshold is None:
                threshold = calibrate(mic)
            elif self.drain_s:
                drain(mic, self.drain_s)

            block_s = BLOCK / SAMPLE_RATE
            preroll_blocks = max(1, int(self.pre_roll_s / block_s))
            ring: deque[np.ndarray] = deque(maxlen=preroll_blocks)
            above = 0
            speaking = False
            frames: list[np.ndarray] = []
            total = 0.0
            silent = 0.0

            log.info(
                "capture ready (threshold=%.4f, tail=%.1fs, max=%.1fs, pre-roll=%.1fs)",
                threshold,
                self.silence_s,
                self.max_s,
                self.pre_roll_s,
            )

            while not self._stop.is_set():
                block = mic.read()
                if block is None:
                    if not self._stop.is_set():
                        self.events.put(AudioFailure("microphone stream ended"))
                    break
                level = rms(block)
                ring.append(block)

                if not speaking:
                    if level >= threshold:
                        above += 1
                        if above >= self.onset_blocks:
                            speaking = True
                            frames = list(ring)
                            total = len(frames) * block_s
                            silent = 0.0
                            above = 0
                            self.events.put(SpeechStarted(time.monotonic()))
                    else:
                        above = 0
                    continue

                frames.append(block)
                total += block_s
                if level < threshold:
                    silent += block_s
                else:
                    silent = 0.0

                finished = silent >= self.silence_s or total >= self.max_s
                if not finished:
                    continue

                if total >= MIN_UTTERANCE_S and frames:
                    self.events.put(
                        UtteranceReady(
                            audio=np.concatenate(frames),
                            duration_s=total,
                            at=time.monotonic(),
                        )
                    )
                speaking = False
                frames = []
                total = 0.0
                silent = 0.0
                above = 0
        except Exception as exc:
            log.exception("audio capture failed")
            self.events.put(AudioFailure(str(exc)))
        finally:
            if created and mic is not None:
                try:
                    mic.close()
                except Exception:
                    log.debug("could not close microphone", exc_info=True)
            log.info("capture stopped")
