"""OpenAI Whisper speech-to-text through Hugging Face transformers.

The spec names faster-whisper; this module is the seam where that can change.
The rest of the app only calls ``transcribe(audio)`` or ``transcribe_file(path)``,
so a CTranslate2 backend can replace :class:`WhisperSTT` without touching the
listener.

torch and transformers are imported lazily inside :meth:`WhisperSTT._load`, so
importing this module (and the listener tests) never pulls in a heavy runtime.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import wave
import zlib
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
DEFAULT_MODEL = "openai/whisper-base.en"
MIN_SECONDS = 0.02 # the room is quit 
MIN_PEAK = 0.005 #the peak someone is speaking 

#: Hard limits so Whisper can never run away on noise (the "FFFFFF..." bug).
GENERATE_LIMITS = {"max_new_tokens": 128, "no_repeat_ngram_size": 3}

#: Whisper is notorious for inventing these on silence or room noise.
_HALLUCINATIONS = {
    "",
    "you",
    "thank you",
    "thank you very much",
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subscribe to my channel",
    "blank audio",
    "silence",
    "bye",
}


class STTError(RuntimeError):
    """Speech-to-text could not run."""


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load any audio file as mono float32 at ``sample_rate``.

    Prefers ffmpeg (already present on this machine); falls back to the stdlib
    ``wave`` module for 16-bit PCM files when ffmpeg is missing.
    """
    path = Path(path)
    if not path.exists():
        raise STTError(f"audio file not found: {path}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
                "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return np.frombuffer(proc.stdout, dtype=np.float32).copy()
        raise STTError(proc.stderr.decode("utf-8", "replace").strip() or "ffmpeg failed")

    try:
        with wave.open(str(path), "rb") as handle:
            if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
                raise STTError("install ffmpeg to read this file (only 16-bit mono WAV works without it)")
            frames = handle.readframes(handle.getnframes())
            rate = handle.getframerate()
    except wave.Error as exc:
        raise STTError(f"install ffmpeg to read this file: {exc}") from exc

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return _resample(audio, rate, sample_rate)


def _resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or audio.size == 0:
        return audio
    duration = audio.size / float(src)
    count = max(1, int(round(duration * dst)))
    old_x = np.linspace(0.0, duration, audio.size, endpoint=False)
    new_x = np.linspace(0.0, duration, count, endpoint=False)
    return np.interp(new_x, old_x, audio).astype(np.float32)


def looks_degenerate(text: str) -> bool:
    """True for runaway output: 'FFFFFF...', 'no no no no no no', etc."""
    t = text.strip()
    if len(t) > 30:
        # highly repetitive text compresses to almost nothing
        if len(zlib.compress(t.encode("utf-8"))) / len(t.encode("utf-8")) < 0.25:
            return True
    # same word 6+ times in a row ("you you you you you you")
    if re.search(r"\b(\w+)(?:\W+\1\b){5,}", t, flags=re.IGNORECASE):
        return True
    return False


class WhisperSTT:
    """Whisper via ``transformers.pipeline("automatic-speech-recognition")``."""

    def __init__(
        self,
        model: str | None = None,
        device: str | None = None,
        language: str | None = None,
        chunk_length_s: float | None = None,
    ) -> None:
        self.model_name = model or os.getenv("CAZMO_WHISPER_MODEL", DEFAULT_MODEL)
        self.device = device or os.getenv("CAZMO_WHISPER_DEVICE") or None
        self.language = language or os.getenv("CAZMO_WHISPER_LANGUAGE") or None
        # Commands are a few seconds long. Chunking is "very experimental" for
        # Whisper in transformers, so it is off unless you ask for it.
        self.chunk_length_s = chunk_length_s
        self._pipe = None
        self._device_used: str | None = None
        self._load_lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._pipe is not None

    @property
    def english_only(self) -> bool:
        return self.model_name.endswith(".en")

    def warmup(self) -> None:
        """Load the model now instead of on the first utterance."""
        self._load()

    def _load(self) -> None:
        with self._load_lock:  # warmup thread + first utterance must not both load
            if self._pipe is not None:
                return
            try:
                import torch
            except ImportError as exc:
                raise STTError(
                    "torch is not installed; run: "
                    ".venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu"
                ) from exc
            try:
                from transformers import pipeline
            except Exception as exc:  # broken install, missing backend
                raise STTError(f"transformers is not usable: {exc}") from exc

            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            device_arg = 0 if str(device).startswith("cuda") else -1
            log.info(
                "loading Whisper %s on %s (first run downloads ~150 MB)",
                self.model_name,
                device,
            )
            kwargs = {}
            if self.chunk_length_s:
                kwargs["chunk_length_s"] = self.chunk_length_s
            self._pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model_name,
                device=device_arg,
                **kwargs,
            )
            self._device_used = device
            log.info("Whisper ready on %s", device)

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a 16 kHz mono float32 array. Returns ``""`` for silence."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size < int(MIN_SECONDS * SAMPLE_RATE):
            return ""
        if float(np.max(np.abs(audio), initial=0.0)) < MIN_PEAK:
            return ""

        self._load()
        payload = {"array": audio, "sampling_rate": SAMPLE_RATE}
        gen = dict(GENERATE_LIMITS)
        # English-only models (".en") reject language/task and raise ValueError.
        if self.language and not self.english_only:
            gen.update(language=self.language, task="transcribe")
        try:
            result = self._pipe(payload, generate_kwargs=gen)
        except (TypeError, ValueError):
            # Some transformers builds reject some kwargs: retry with limits only.
            result = self._pipe(payload, generate_kwargs=dict(GENERATE_LIMITS))

        text = result.get("text", "") if isinstance(result, dict) else str(result)
        return self._clean(text)

    def transcribe_file(self, path: str | Path) -> str:
        return self.transcribe(load_audio(path))

    @staticmethod
    def _clean(text: str) -> str:
        text = " ".join(str(text).split()).strip()
        probe = text.strip(" .,!?…-").lower()
        if probe in _HALLUCINATIONS:
            return ""
        if looks_degenerate(text):
            log.warning("dropped runaway transcription (%d chars)", len(text))
            return ""
        return text