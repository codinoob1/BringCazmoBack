"""Compatibility entry point for Cazmo's voice pipeline.

The implementation now lives in three focused modules:

* :mod:`voice.audio` -- always-on capture, VAD, pre-roll and endpointing;
* :mod:`voice.playback` -- stoppable sentence-by-sentence Piper playback;
* :mod:`voice.session` -- conversation mode, barge-in and turn cancellation.

This file keeps the historical imports (``rms``, ``strip_wake``,
``handle_transcript``, ``run_voice_loop``) working for tests, the CLI and
``main.py``. It contains no audio loop of its own.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import config
from voice.audio import (
    BLOCK,
    DEFAULT_THRESHOLD,
    MIN_UTTERANCE_S,
    NOISE_FACTOR,
    SAMPLE_RATE,
    AudioCapture,
    AudioError,
    AudioFailure,
    MicStream,
    SpeechStarted,
    UtteranceReady,
    calibrate,
    drain,
    record_until_silence,
    rms,
    wait_for_speech,
)
from voice.session import VoiceSession
from voice.turns import TurnOutcome, handle_transcript, plan_turn, strip_wake

log = logging.getLogger("cazmo.voice")

# Backwards-compatible name for code that imported the old class.
VoiceListener = VoiceSession

__all__ = [
    "AudioCapture",
    "AudioError",
    "AudioFailure",
    "BLOCK",
    "DEFAULT_THRESHOLD",
    "MIN_UTTERANCE_S",
    "MicStream",
    "NOISE_FACTOR",
    "SAMPLE_RATE",
    "SpeechStarted",
    "TurnOutcome",
    "UtteranceReady",
    "VoiceListener",
    "VoiceSession",
    "calibrate",
    "drain",
    "handle_transcript",
    "plan_turn",
    "record_until_silence",
    "rms",
    "run_voice_loop",
    "strip_wake",
    "wait_for_speech",
]


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )


def run_voice_loop(bus, **kwargs) -> None:
    """Thread target used by ``main.py``."""
    _configure_logging()
    session = VoiceSession(bus, **kwargs)
    try:
        session.run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # mic missing, model failure, ...
        log.exception("voice loop stopped")
        bus.fail(f"voice loop stopped: {exc}")
    finally:
        session.stop()


# --------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m voice.listener",
        description="Cazmo's voice pipeline (Whisper + router + streaming brain + Piper).",
    )
    parser.add_argument("--wav", type=Path, help="transcribe one file and exit (no microphone)")
    parser.add_argument("--model", help="Hugging Face Whisper model id")
    parser.add_argument("--device", help="cpu or cuda (default: auto)")
    parser.add_argument("--language", help="force a language for multilingual models")
    parser.add_argument("--require-wake", action="store_true", help='strict mode: only act on "Cazmo ..."')
    parser.add_argument(
        "--bare-agent",
        action="store_true",
        help="development mode: start with conversation mode already active",
    )
    parser.add_argument("--no-tts", action="store_true", help="do not speak replies")
    parser.add_argument("--no-agent", action="store_true", help="router phrases only, no Gemini")
    parser.add_argument("--threshold", type=float, help="speech threshold (default: calibrated)")
    parser.add_argument(
        "--silence",
        type=float,
        default=config.SILENCE_TAIL_S,
        help=f"seconds of silence to end a turn (default: {config.SILENCE_TAIL_S:g})",
    )
    parser.add_argument(
        "--max-utterance",
        type=float,
        default=config.MAX_UTTERANCE_S,
        help=f"maximum seconds per turn (default: {config.MAX_UTTERANCE_S:g})",
    )
    parser.add_argument("--mic", help="PipeWire/PulseAudio source name (default: system default)")
    args = parser.parse_args(argv)

    _configure_logging()

    if args.wav:
        from voice.stt import WhisperSTT, load_audio

        stt = WhisperSTT(model=args.model, device=args.device, language=args.language)
        text = stt.transcribe(load_audio(args.wav))
        print(f"heard: {text!r}")
        print(
            handle_transcript(
                text,
                require_wake=args.require_wake,
                agent_requires_wake=not args.bare_agent,
            )
        )
        return 0

    from core.events import Bus

    bus = Bus()
    bus.reply_text.connect(lambda text: print(f"Cazmo: {text}", flush=True))
    bus.error.connect(lambda message: print(f"[error] {message}", flush=True))
    bus.interrupted.connect(lambda reason: print(f"[interrupted] {reason}", flush=True))

    session = VoiceSession(
        bus,
        use_tts=not args.no_tts,
        use_agent=not args.no_agent,
        require_wake=args.require_wake,
        start_awake=args.bare_agent,
        model=args.model,
        device=args.device,
        language=args.language,
        threshold=args.threshold,
        silence_s=args.silence,
        max_s=args.max_utterance,
        mic_target=args.mic,
    )
    try:
        session.run()
    except KeyboardInterrupt:
        session.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
