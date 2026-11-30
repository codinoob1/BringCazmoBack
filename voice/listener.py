"""The always-on microphone loop.

``listener.py`` owns the mic, silence detection, Whisper, router dispatch and
(optionally) Piper playback. It runs in a daemon thread and talks to the UI only
through :class:`core.events.Bus`, per the spec's threading rule.

Microphone capture lives here on purpose: the spec's ``voice/`` tree only lists
listener, wakeword, stt and tts. The backend is one function
(:func:`_record_command`) so PipeWire can be swapped for ALSA (or WASAPI later)
without touching the loop.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core import personality, router
from core.events import State

log = logging.getLogger("cazmo.voice")

SAMPLE_RATE = 16000
BLOCK = 480  # 30 ms at 16 kHz
DEFAULT_THRESHOLD = 0.008
NOISE_FACTOR = 2.5
MIN_UTTERANCE_S = 0.35

# Whisper hears the name as Kazmo/Cosmo/Casmo/Kesmo/Cersmo... All of them share
# the shape c/k/g + vowel-ish body + "mo"; "case", "combo" and "cameo" do not.
_WAKE_SHAPE = re.compile(r"^[ckg][a-z]{1,4}mo$")
_WAKE_LEAD_INS = {"hey", "ok", "okay"}


class AudioError(RuntimeError):
    """The microphone could not be opened or read."""


# --------------------------------------------------------------------- audio


def _record_commands(target: str | None = None) -> list[list[str]]:
    """Every way we know to capture 16 kHz mono s16 on this OS, best first.

    s16, not f32: PipeWire's float conversion on this machine emits a drifting
    DC offset with saturated blocks. ffmpeg also handles the ~0.3 s source
    wake-up cleanly, and its stdout stream is reliable (raw pw-record stdout is
    not on this PipeWire build). 16-bit is plenty for speech; MicStream converts
    to float32.
    """
    target = target or os.getenv("CAZMO_MIC_TARGET")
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
    preroll_blocks: int = 10,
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
    tail_s: float = 0.7,
    max_s: float = 12.0,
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


# --------------------------------------------------------------------- routing


def _looks_like_wake(token: str) -> bool:
    """Whisper rarely spells "Cazmo" the same way twice."""
    return bool(_WAKE_SHAPE.match(token))


def strip_wake(text: str) -> tuple[bool, str]:
    """Return ``(woke, remainder)`` for ``"Cazmo, I'm back"`` -> ``(True, "im back")``.

    Tolerates STT spellings such as "Kazmo", "Cosmo" and "Cersmo", and optional
    "hey"/"ok" lead-ins.
    """
    normal = router.normalize(text)
    tokens = normal.split()
    if not tokens:
        return False, normal

    index = 0
    if tokens[0] in _WAKE_LEAD_INS and len(tokens) > 1:
        index = 1
    if not _looks_like_wake(tokens[index]):
        return False, normal
    return True, " ".join(tokens[index + 1:]).strip()


@dataclass(frozen=True, slots=True)
class TurnOutcome:
    """What the listener should do with one transcript."""

    status: str  # "empty" | "ignored" | "quiet" | "fast_path" | "agent"
    text: str = ""
    intent: str | None = None
    reply: str | None = None
    announcement: str | None = None
    state: State | None = None
    quiet_seconds: int = 0


def handle_transcript(
    text: str,
    *,
    require_wake: bool = False,
    agent_requires_wake: bool = True,
    woken: bool | None = None,
    agent=None,
    quiet_until: float = 0.0,
    now: float | None = None,
) -> TurnOutcome:
    """Turn one transcript into an outcome. Pure: no mic, no Qt, no network.

    Fast paths stay bare: "I'm back" never needs the wake word. The brain and
    local model require "Cazmo ..." unless ``woken`` is set by the 8-second
    follow-up window (or by a future openWakeWord detector).
    """
    normal = router.normalize(text)
    if not normal:
        return TurnOutcome("empty")

    woke, remainder = strip_wake(text)
    effective_woken = woke or bool(woken)
    if require_wake and not effective_woken:
        return TurnOutcome("ignored", text=normal)

    query = remainder if woke else normal
    if woke and not query:
        return TurnOutcome(
            "fast_path",
            text=normal,
            intent="wake",
            reply=personality.random_line("wake"),
            state=State.LISTENING,
        )

    moment = time.monotonic() if now is None else now
    result = router.route(query)

    if result is not None:
        if moment < quiet_until and not result.is_quiet:
            return TurnOutcome("quiet", text=normal, intent=result.intent)
        return TurnOutcome(
            "fast_path",
            text=normal,
            intent=result.intent,
            reply=result.reply,
            state=result.state,
            quiet_seconds=result.quiet_seconds,
        )

    if moment < quiet_until:
        return TurnOutcome("quiet", text=normal)

    if agent is None or (agent_requires_wake and not effective_woken):
        return TurnOutcome("ignored", text=normal)

    answer = agent.ask(query)
    reply = str(getattr(answer, "text", answer) or "").strip()
    if not reply:
        return TurnOutcome("ignored", text=normal)
    switched = bool(getattr(answer, "switched", False))
    announcement = personality.random_line("local_fallback") if switched else None
    return TurnOutcome(
        "agent",
        text=normal,
        reply=reply,
        announcement=announcement,
        state=State.SPEAKING,
    )


# --------------------------------------------------------------------- listener


class VoiceListener:
    def __init__(
        self,
        bus,
        *,
        stt=None,
        tts=None,
        agent=None,
        use_agent: bool = True,
        use_tts: bool = True,
        require_wake: bool = False,
        agent_requires_wake: bool = True,
        followup_s: float = 8.0,
        threshold: float | None = None,
        silence_s: float = 0.5,
        max_s: float = 12.0,
        model: str | None = None,
        device: str | None = None,
        language: str | None = None,
        mic_target: str | None = None,
    ) -> None:
        self.bus = bus
        self._stt = stt
        self._tts = tts
        self._agent = agent
        self.use_agent = use_agent
        self.use_tts = use_tts
        self.require_wake = require_wake
        self.agent_requires_wake = agent_requires_wake
        self.followup_s = followup_s
        self.threshold = threshold
        self.silence_s = silence_s
        self.max_s = max_s
        self.model = model
        self.device = device
        self.language = language
        self.mic_target = mic_target
        self.quiet_until = 0.0
        self.followup_until = 0.0
        self._stop = threading.Event()
        self._warned_tts = False

    @property
    def is_quiet(self) -> bool:
        return time.monotonic() < self.quiet_until

    def stop(self) -> None:
        self._stop.set()

    # -------------------------------------------------------------- resources

    def _get_stt(self):
        if self._stt is None:
            from voice.stt import WhisperSTT

            self._stt = WhisperSTT(model=self.model, device=self.device, language=self.language)
        return self._stt

    def _get_tts(self):
        if not self.use_tts:
            return None
        if self._tts is None:
            from voice.tts import PiperTTS

            self._tts = PiperTTS()
        return self._tts

    def _get_agent(self):
        if not self.use_agent:
            return None
        if self._agent is None:
            from core.agent import Agent

            self._agent = Agent(bus=self.bus)
        return self._agent

    # -------------------------------------------------------------- main loop

    def run(self) -> None:
        stt = self._get_stt()
        tts = self._get_tts()
        if tts is not None and not tts.available:
            log.warning("Piper is not ready (%s); replies will be text only", tts.missing())

        warmup = getattr(stt, "warmup", None)
        if callable(warmup):
            try:
                warmup()  # load Whisper now, not on the first utterance
            except Exception as exc:
                log.warning("Whisper warmup failed: %s", exc)

        with MicStream(self.mic_target) as mic:
            threshold = self.threshold
            if threshold is None:
                threshold = calibrate(mic)
            else:
                drain(mic)
            log.info(
                "listening (require_wake=%s, agent_requires_wake=%s, followup=%.1fs, model=%s)",
                self.require_wake,
                self.agent_requires_wake,
                self.followup_s,
                getattr(stt, "model_name", "?"),
            )
            while not self._stop.is_set():
                onset = wait_for_speech(mic, threshold, self._stop)
                if onset is None:
                    break

                self.bus.set_state(State.LISTENING)
                audio = record_until_silence(
                    mic, threshold, self._stop, tail_s=self.silence_s, max_s=self.max_s, preroll=onset
                )
                if audio.size < int(MIN_UTTERANCE_S * SAMPLE_RATE):
                    self.bus.set_state(State.IDLE)
                    continue

                self.bus.set_state(State.THINKING)
                try:
                    text = stt.transcribe(audio)
                except Exception as exc:  # model load, torch, audio
                    log.exception("transcription failed")
                    self.bus.fail(str(exc))
                    self.bus.set_state(State.IDLE)
                    continue

                if not text:
                    self.bus.set_state(State.IDLE)
                    continue

                self.bus.heard(text)
                log.info("heard: %s", text)
                outcome = handle_transcript(
                    text,
                    require_wake=self.require_wake,
                    agent_requires_wake=self.agent_requires_wake,
                    woken=time.monotonic() < self.followup_until,
                    agent=self._get_agent(),
                    quiet_until=self.quiet_until,
                )
                self._apply(outcome, tts)

        log.info("voice loop stopped")

    # -------------------------------------------------------------- reactions

    def _apply(self, outcome: TurnOutcome, tts) -> None:
        if outcome.status == "empty":
            self.bus.set_state(State.IDLE)
            return
        if outcome.status == "ignored":
            log.info("ignored: %s", outcome.text)
            self.bus.set_state(State.IDLE)
            return
        if outcome.status == "quiet":
            log.info("quiet mode, ignored: %s", outcome.text)
            return

        # A wake-only greeting opens a short window where the next sentence
        # does not need the wake word. Any handled turn closes it again.
        if outcome.status == "fast_path" and outcome.intent == "wake":
            self.followup_until = time.monotonic() + self.followup_s
            log.info("follow-up window open for %.1f s", self.followup_s)
        elif outcome.status in {"fast_path", "agent"}:
            self.followup_until = 0.0

        if outcome.quiet_seconds:
            self.quiet_until = time.monotonic() + outcome.quiet_seconds
            log.info("quiet for %d s", outcome.quiet_seconds)

        state = outcome.state or State.IDLE
        self.bus.set_state(state)
        if not outcome.reply:
            return

        spoken = outcome.reply
        if outcome.announcement:
            spoken = f"{outcome.announcement} {spoken}".strip()
            log.info("local fallback announced")
        self.bus.say(spoken)
        self._speak(spoken, state, tts)

    def _speak(self, text: str, final_state: State, tts) -> None:
        if tts is None or not tts.available:
            if tts is not None and not self._warned_tts:
                log.warning("TTS unavailable (%s); replies are text only", tts.missing())
                self._warned_tts = True
            self._stop.wait(min(2.0, 0.06 * len(text)))
            self.bus.set_state(_settle(final_state))
            return

        self.bus.set_state(State.SPEAKING)
        try:
            tts.speak(text)
        except Exception as exc:
            log.warning("TTS failed: %s", exc)
        self.bus.set_state(_settle(final_state))


def _settle(state: State) -> State:
    """Transient states fall back to IDLE; HAPPY/SLEEPY are kept."""
    if state in (State.LISTENING, State.THINKING, State.SPEAKING):
        return State.IDLE
    return state


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )


def run_voice_loop(bus, **kwargs) -> None:
    """Thread target used by ``main.py``."""
    _configure_logging()
    listener = VoiceListener(bus, **kwargs)
    try:
        listener.run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # mic missing, model failure, ...
        log.exception("voice loop stopped")
        bus.fail(f"voice loop stopped: {exc}")
    finally:
        listener.stop()


# --------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m voice.listener",
        description="Cazmo's microphone loop (Whisper + router + Piper).",
    )
    parser.add_argument("--wav", type=Path, help="transcribe one file and exit (no microphone)")
    parser.add_argument("--model", help="Hugging Face Whisper model id")
    parser.add_argument("--device", help="cpu or cuda (default: auto)")
    parser.add_argument("--language", help="force a language for multilingual models")
    parser.add_argument("--require-wake", action="store_true", help='strict mode: only act on "Cazmo ..."')
    parser.add_argument(
        "--bare-agent",
        action="store_true",
        help="development mode: let the brain answer without the wake word",
    )
    parser.add_argument(
        "--followup",
        type=float,
        default=8.0,
        help="seconds after a wake-only greeting where the brain still listens (default: 8)",
    )
    parser.add_argument("--no-tts", action="store_true", help="do not speak replies")
    parser.add_argument("--no-agent", action="store_true", help="router phrases only, no Gemini")
    parser.add_argument("--threshold", type=float, help="speech threshold (default: calibrated)")
    parser.add_argument("--silence", type=float, default=0.5, help="seconds of silence to stop")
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

    listener = VoiceListener(
        bus,
        use_tts=not args.no_tts,
        use_agent=not args.no_agent,
        require_wake=args.require_wake,
        agent_requires_wake=not args.bare_agent,
        followup_s=args.followup,
        model=args.model,
        device=args.device,
        language=args.language,
        threshold=args.threshold,
        silence_s=args.silence,
        mic_target=args.mic,
    )
    try:
        listener.run()
    except KeyboardInterrupt:
        listener.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
