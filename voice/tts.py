"""Piper text-to-speech.

Piper runs as a subprocess (``piper`` from the ``piper-tts`` package), so no
onnxruntime import leaks into the Qt process. Audio is synthesised to a
temporary WAV under ``/tmp/opencode``, played with PipeWire's ``pw-play``
(falling back to ALSA ``aplay``), then deleted -- nothing is kept on disk.

:meth:`PiperTTS.synthesize_to_file` is the seam used by the stoppable speech
player; :meth:`PiperTTS.speak` remains as the simple blocking helper.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOICE_DIR = PROJECT_ROOT / "assets" / "models" / "piper"
DEFAULT_VOICE = "en_US-lessac-medium"

#: The prebuilt Piper release (bundled onnxruntime + espeak-ng). Python 3.15 has
#: no onnxruntime wheel, so `pip install piper-tts` cannot work on this machine.
BUNDLED_PIPER = PROJECT_ROOT / "assets" / "piper" / "piper"
BUNDLED_ESPEAK = PROJECT_ROOT / "assets" / "piper" / "espeak-ng-data"


class TTSError(RuntimeError):
    """Speech synthesis or playback could not run."""


def _find_piper() -> str | None:
    """Prefer the bundled release, then the venv, then PATH."""
    if BUNDLED_PIPER.exists():
        return str(BUNDLED_PIPER)
    candidate = Path(sys.executable).with_name("piper")
    if candidate.exists():
        return str(candidate)
    return shutil.which("piper")


def _find_player() -> str | None:
    for name in ("pw-play", "paplay", "aplay"):
        path = shutil.which(name)
        if path:
            return path
    return None


class PiperTTS:
    def __init__(self, voice: str | None = None, length_scale: float | None = None) -> None:
        self.voice = voice or os.getenv("CAZMO_PIPER_VOICE", DEFAULT_VOICE)
        model = os.getenv("CAZMO_PIPER_MODEL")
        self.model = Path(model) if model else VOICE_DIR / f"{self.voice}.onnx"
        self.piper = _find_piper()
        self.player = _find_player()
        self.length_scale = length_scale or os.getenv("CAZMO_PIPER_LENGTH_SCALE")

    @property
    def can_synthesize(self) -> bool:
        """True when Piper and the voice model are present.

        Playback is handled by :mod:`voice.playback`, so a missing ``pw-play``
        does not prevent synthesis.
        """
        return bool(self.piper and self.model.exists())

    @property
    def available(self) -> bool:
        return bool(self.can_synthesize and self.player)

    def missing(self) -> str:
        """Human-readable list of what still needs installing."""
        problems = []
        if not self.piper:
            problems.append("piper CLI (.venv/bin/pip install piper-tts)")
        if not self.player:
            problems.append("an audio player (pw-play, paplay or aplay)")
        if not self.model.exists():
            problems.append(f"voice model {self.model}")
        return ", ".join(problems) or "unknown"

    def synthesize_to_file(self, text: str, path: str | Path | None = None) -> Path:
        """Render ``text`` to a WAV file and return its path.

        The caller owns the file and must remove it. This is deliberately
        separate from playback so :class:`voice.playback.SpeechPlayer` can
        launch and stop the player process independently.
        """
        text = (text or "").strip()
        if not text:
            raise TTSError("cannot synthesise empty text")
        if not self.can_synthesize:
            raise TTSError(f"Piper is not ready: {self.missing()}")

        destination = Path(path) if path is not None else Path(self._temp_path())
        try:
            self._synthesize(text, str(destination))
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        return destination

    def speak(self, text: str) -> bool:
        """Synthesise and play ``text``. Blocking; call from a worker thread."""
        text = (text or "").strip()
        if not text:
            return False
        if not self.available:
            raise TTSError(f"Piper is not ready: {self.missing()}")

        path = self.synthesize_to_file(text)
        try:
            self._play(str(path))
            return True
        finally:
            try:
                path.unlink()
            except OSError:
                pass

    # ------------------------------------------------------------------ internals

    def _synthesize(self, text: str, path: str) -> None:
        base = [self.piper, "--model", str(self.model)]
        if BUNDLED_ESPEAK.is_dir() and Path(self.piper) == BUNDLED_PIPER:
            base += ["--espeak_data", str(BUNDLED_ESPEAK)]
        if self.length_scale:
            base += ["--length_scale", str(self.length_scale)]

        # piper's flag spelling has changed across releases.
        last_error = ""
        for flag in ("--output_file", "-f", "--output-file"):
            proc = subprocess.run(
                [*base, flag, path],
                input=text.encode("utf-8"),
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and Path(path).exists() and Path(path).stat().st_size > 0:
                return
            last_error = proc.stderr.decode("utf-8", "replace").strip()
            if "unrecognized" not in last_error.lower() and "unknown" not in last_error.lower():
                break
        raise TTSError(last_error[-500:] or "piper produced no audio")

    def _play(self, path: str) -> None:
        proc = subprocess.run([self.player, path], capture_output=True, check=False)
        if proc.returncode != 0:
            message = proc.stderr.decode("utf-8", "replace").strip()
            raise TTSError(message[-500:] or "audio playback failed")

    @staticmethod
    def _temp_path() -> str:
        directory = "/tmp/opencode" if os.path.isdir("/tmp/opencode") else None
        handle = tempfile.NamedTemporaryFile(
            prefix="cazmo-", suffix=".wav", delete=False, dir=directory
        )
        handle.close()
        return handle.name
