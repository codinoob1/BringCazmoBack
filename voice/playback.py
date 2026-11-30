"""Stoppable sentence-by-sentence speech playback.

The old listener called ``PiperTTS.speak`` synchronously, so it could not read
the microphone while Cazmo was talking. This module owns a small queue and a
worker thread instead:

* the brain streams text in;
* complete sentences are synthesised and played one at a time;
* :meth:`SpeechPlayer.stop` kills the current player process and drains queued
  sentences, which is what makes barge-in feel immediate.

Only the worker thread runs Piper or ``pw-play``. The session communicates
with it through ``PlaybackEvent`` objects, so Qt is never touched here.
"""

from __future__ import annotations

import logging
import os
import queue
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from voice.tts import TTSError, _find_player

log = logging.getLogger("cazmo.playback")

# A boundary is punctuation followed by whitespace. Keeping the whitespace in
# the lookahead means a streamed chunk ending in "." is not split until the
# next chunk (or the final flush) arrives.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class PlaybackEvent:
    """One event from the playback thread."""

    kind: str  # "started" | "spoken" | "idle" | "error"
    text: str = ""
    message: str = ""


def split_sentences(text: str) -> list[str]:
    """Split a finished reply into speakable sentences."""
    parts = _SENTENCE_BOUNDARY.split((text or "").strip())
    return [part.strip() for part in parts if part.strip()]


def pop_sentences(buffer: str) -> tuple[list[str], str]:
    """Return ``(complete_sentences, remainder)`` for a streaming buffer.

    A trailing sentence without punctuation stays in the remainder so it can be
    spoken after ``BrainDone``.
    """
    if not buffer:
        return [], ""
    parts = _SENTENCE_BOUNDARY.split(buffer)
    if len(parts) <= 1:
        return [], buffer
    complete = [part.strip() for part in parts[:-1] if part.strip()]
    return complete, parts[-1]


class SpeechPlayer:
    """A queue-backed Piper player with an immediate ``stop()``."""

    def __init__(
        self,
        tts=None,
        *,
        player_cmd: str | list[str] | None = None,
        on_event=None,
        poll_s: float = 0.1,
    ) -> None:
        self._tts = tts
        self._player_cmd = player_cmd if player_cmd is not None else _find_player()
        self._on_event = on_event
        self._poll_s = max(0.02, float(poll_s))
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._epoch = 0
        self._proc: subprocess.Popen | None = None
        self._busy = False
        self._shutdown = threading.Event()
        self._thread: threading.Thread | None = None
        self._warned_unavailable = False

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._shutdown.clear()
        self._thread = threading.Thread(target=self._run, name="cazmo-playback", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._shutdown.set()
        self.stop()
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=2.0)

    # ------------------------------------------------------------------ public API

    def enqueue(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            epoch = self._epoch
        self._queue.put((epoch, text))

    def stop(self) -> None:
        """Stop the current sentence and discard everything queued behind it."""
        with self._lock:
            self._epoch += 1
            proc = self._proc
            self._proc = None

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        drained = False
        while True:
            try:
                self._queue.get_nowait()
                drained = True
            except queue.Empty:
                break

        with self._lock:
            self._busy = False
        if proc is not None or drained:
            self._emit(PlaybackEvent("idle"))

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def is_busy(self) -> bool:
        """True while a sentence is queued, synthesising or playing."""
        with self._lock:
            return self._busy or not self._queue.empty()

    # ------------------------------------------------------------------ worker

    def _run(self) -> None:
        while not self._shutdown.is_set():
            try:
                item = self._queue.get(timeout=self._poll_s)
            except queue.Empty:
                continue
            if item is None:
                break

            epoch, text = item
            with self._lock:
                if epoch != self._epoch:
                    continue
                self._busy = True

            path: Path | None = None
            proc = None
            try:
                if (
                    not self._tts
                    or not getattr(self._tts, "can_synthesize", False)
                    or not self._player_cmd
                ):
                    self._warn_unavailable()
                    continue

                path = self._tts.synthesize_to_file(text)
                with self._lock:
                    if epoch != self._epoch or self._shutdown.is_set():
                        continue

                command = self._command(path)
                if command is None:
                    raise TTSError("no audio player (pw-play, paplay or aplay)")

                proc = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with self._lock:
                    if epoch != self._epoch:
                        self._terminate(proc)
                        continue
                    self._proc = proc

                self._emit(PlaybackEvent("started", text))
                returncode = proc.wait()
                if returncode == 0 and epoch == self._current_epoch():
                    self._emit(PlaybackEvent("spoken", text))
                elif returncode not in (0, -15):
                    self._emit(PlaybackEvent("error", text, f"player exited {returncode}"))
            except Exception as exc:
                log.warning("speech playback failed: %s", exc)
                self._emit(PlaybackEvent("error", text, str(exc)))
            finally:
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                    self._busy = False
                if path is not None:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
                if self._queue.empty() and not self.is_playing:
                    self._emit(PlaybackEvent("idle"))

        log.info("playback stopped")

    def _current_epoch(self) -> int:
        with self._lock:
            return self._epoch

    def _command(self, path: Path) -> list[str] | None:
        command = self._player_cmd
        if not command:
            return None
        if isinstance(command, str):
            return [command, str(path)]
        return [*command, str(path)]

    @staticmethod
    def _terminate(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _warn_unavailable(self) -> None:
        if self._warned_unavailable:
            return
        self._warned_unavailable = True
        log.warning("TTS is not available; replies will be text only")

    def _emit(self, event: PlaybackEvent) -> None:
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception:
            log.debug("playback event handler failed", exc_info=True)
