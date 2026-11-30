"""The voice traffic controller.

One thread owns the session state machine; the capture and playback modules
have their own worker threads and communicate only through queues. That split
is what makes barge-in possible:

* capture keeps reading while Cazmo talks;
* ``SpeechStarted`` stops playback and cancels the in-flight brain stream;
* old brain events carry a turn id and are discarded;
* conversation mode stays open until the user says "go to sleep".
"""

from __future__ import annotations

import logging
import queue
import threading
import time

from config import (
    AUDIO_DRAIN_S,
    BARGE_IN_ONSET_BLOCKS,
    MAX_UTTERANCE_S,
    PRE_ROLL_S,
    SILENCE_TAIL_S,
)
from core import personality
from core.agent import Agent, BrainDone, BrainError, BrainStart, BrainText
from core.events import State
from voice.audio import AudioCapture, AudioFailure, SpeechStarted, UtteranceReady
from voice.playback import PlaybackEvent, SpeechPlayer, pop_sentences
from voice.turns import plan_turn

log = logging.getLogger("cazmo.session")


class VoiceSession:
    """Conversation mode, barge-in and turn cancellation."""

    def __init__(
        self,
        bus,
        *,
        stt=None,
        tts=None,
        agent=None,
        player=None,
        capture=None,
        use_agent: bool = True,
        use_tts: bool = True,
        require_wake: bool = False,
        agent_requires_wake: bool = True,
        start_awake: bool = False,
        threshold: float | None = None,
        silence_s: float = SILENCE_TAIL_S,
        max_s: float = MAX_UTTERANCE_S,
        pre_roll_s: float = PRE_ROLL_S,
        onset_blocks: int = BARGE_IN_ONSET_BLOCKS,
        drain_s: float = AUDIO_DRAIN_S,
        model: str | None = None,
        device: str | None = None,
        language: str | None = None,
        mic_target: str | None = None,
    ) -> None:
        self.bus = bus
        self._stt = stt
        self._tts = tts
        self._agent = agent
        self._player = player
        self._capture = capture
        self.use_agent = use_agent
        self.use_tts = use_tts
        self.require_wake = require_wake
        self.agent_requires_wake = agent_requires_wake
        self.model = model
        self.device = device
        self.language = language
        self.mic_target = mic_target
        self.threshold = threshold
        self.silence_s = silence_s
        self.max_s = max_s
        self.pre_roll_s = pre_roll_s
        self.onset_blocks = onset_blocks
        self.drain_s = drain_s

        self.conversation_active = bool(start_awake)
        self.quiet_until = 0.0

        self._events: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._turn_seq = 0
        self._active_turn = 0
        self._brain_cancel: threading.Event | None = None
        self._brain_thread: threading.Thread | None = None
        self._brain_active = False

        self._reply_buffer = ""
        self._spoken_parts: list[str] = []
        self._current_user = ""
        self._reply_remembered = False
        self._reply_state = State.IDLE
        self._announcement = ""

    # ------------------------------------------------------------------ lifecycle

    @property
    def is_quiet(self) -> bool:
        return time.monotonic() < self.quiet_until

    def stop(self) -> None:
        self._stop.set()
        if self._brain_cancel is not None:
            self._brain_cancel.set()
        if self._capture is not None:
            stop = getattr(self._capture, "stop", None)
            if callable(stop):
                stop()
        if self._player is not None:
            stop = getattr(self._player, "stop", None)
            if callable(stop):
                stop()

    def run(self) -> None:
        stt = self._get_stt()
        tts = self._get_tts()
        if tts is not None and not tts.available:
            log.warning("Piper is not ready (%s); replies will be text only", tts.missing())

        warmup = getattr(stt, "warmup", None)
        if callable(warmup):
            try:
                warmup()
            except Exception as exc:
                log.warning("Whisper warmup failed: %s", exc)

        if self._player is None:
            self._player = SpeechPlayer(tts=tts, on_event=self._on_playback_event)
        self._player.start()

        if self._capture is None:
            self._capture = AudioCapture(
                events=self._events,
                threshold=self.threshold,
                mic_target=self.mic_target,
                silence_s=self.silence_s,
                max_s=self.max_s,
                pre_roll_s=self.pre_roll_s,
                onset_blocks=self.onset_blocks,
                drain_s=self.drain_s,
            )
        self._capture.start()

        self.bus.set_state(State.LISTENING if self.conversation_active else State.IDLE)
        log.info(
            "voice session ready (conversation=%s, require_wake=%s, model=%s)",
            self.conversation_active,
            self.require_wake,
            getattr(stt, "model_name", "?"),
        )

        try:
            while not self._stop.is_set():
                try:
                    item = self._events.get(timeout=0.2)
                except queue.Empty:
                    continue
                if isinstance(item, tuple) and len(item) == 2:
                    turn_id, event = item
                else:
                    turn_id, event = None, item
                if turn_id is not None and turn_id != self._active_turn:
                    continue
                self._handle_event(event)
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        self._stop.set()
        if self._brain_cancel is not None:
            self._brain_cancel.set()
        if self._capture is not None:
            self._capture.stop()
            join = getattr(self._capture, "join", None)
            if callable(join):
                join()
        if self._player is not None:
            shutdown = getattr(self._player, "shutdown", None)
            if callable(shutdown):
                shutdown()
        self.bus.set_state(State.IDLE)
        log.info("voice session stopped")

    # ------------------------------------------------------------------ resources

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
            self._agent = Agent(bus=self.bus)
        return self._agent

    # ------------------------------------------------------------------ event loop

    def _handle_event(self, event) -> None:
        if isinstance(event, SpeechStarted):
            self._on_speech_started()
        elif isinstance(event, UtteranceReady):
            self._on_utterance(event.audio)
        elif isinstance(event, AudioFailure):
            log.error("audio capture stopped: %s", event.message)
            self.bus.fail(f"microphone stopped: {event.message}")
            self.stop()
        elif isinstance(event, PlaybackEvent):
            self._on_playback(event)
        elif isinstance(event, BrainStart):
            self._on_brain_start(event)
        elif isinstance(event, BrainText):
            self._on_brain_text(event)
        elif isinstance(event, BrainDone):
            self._on_brain_done(event)
        elif isinstance(event, BrainError):
            self._on_brain_error(event)
        else:
            log.debug("unknown session event: %r", event)

    def _on_speech_started(self) -> None:
        if self._brain_active or self._player_busy():
            self._interrupt()
        elif self.conversation_active:
            self.bus.set_state(State.LISTENING)

    def _on_utterance(self, audio) -> None:
        self.bus.set_state(State.THINKING)
        try:
            text = self._get_stt().transcribe(audio)
        except Exception as exc:
            log.exception("transcription failed")
            self.bus.fail(str(exc))
            self._resting_state()
            return

        if not text:
            self._resting_state()
            return

        self.bus.heard(text)
        log.info("heard: %s", text)
        agent = self._get_agent()
        plan = plan_turn(
            text,
            require_wake=self.require_wake,
            agent_requires_wake=self.agent_requires_wake,
            agent_available=agent is not None,
            woken=self.conversation_active,
            quiet_until=self.quiet_until,
        )

        if plan.woke:
            self.conversation_active = True

        if plan.status in {"empty", "ignored"}:
            if plan.status == "ignored":
                log.info("ignored: %s", plan.text)
            self._resting_state()
            return

        if plan.status == "quiet":
            log.info("quiet mode, ignored: %s", plan.text)
            self._resting_state()
            return

        if plan.status == "fast_path":
            if plan.intent == "sleep":
                self.conversation_active = False
                log.info("conversation mode closed")
            elif plan.intent == "wake":
                self.conversation_active = True
            if plan.quiet_seconds:
                self.quiet_until = time.monotonic() + plan.quiet_seconds
                log.info("quiet for %d s", plan.quiet_seconds)

            self._reply_state = plan.state or State.IDLE
            self.bus.set_state(plan.state or State.IDLE)
            if plan.reply:
                self.bus.say(plan.reply)
                self._enqueue(plan.reply)
            else:
                self._settle_now()
            return

        if plan.status == "agent":
            if plan.woke:
                self.conversation_active = True
            self._start_brain(plan.query or "")

    def _start_brain(self, query: str) -> None:
        agent = self._get_agent()
        if agent is None or not query:
            self._resting_state()
            return

        if self._brain_cancel is not None:
            self._brain_cancel.set()

        self._turn_seq += 1
        turn_id = self._turn_seq
        self._active_turn = turn_id
        cancel = threading.Event()
        self._brain_cancel = cancel
        self._brain_active = True
        self._current_user = query
        self._reply_buffer = ""
        self._spoken_parts = []
        self._reply_remembered = False
        self._announcement = ""
        self._reply_state = State.SPEAKING
        self.bus.set_state(State.THINKING)

        self._brain_thread = threading.Thread(
            target=self._brain_worker,
            args=(turn_id, query, cancel, agent),
            name=f"cazmo-brain-{turn_id}",
            daemon=True,
        )
        self._brain_thread.start()

    def _brain_worker(self, turn_id: int, query: str, cancel: threading.Event, agent) -> None:
        try:
            stream = getattr(agent, "stream", None)
            if callable(stream):
                events = stream(query, cancel=cancel)
                try:
                    for event in events:
                        if cancel.is_set():
                            break
                        self._events.put((turn_id, event))
                finally:
                    close = getattr(events, "close", None)
                    if callable(close):
                        close()
                return

            answer = agent.ask(query)
            if cancel.is_set():
                return
            text = str(getattr(answer, "text", answer) or "")
            backend = str(getattr(answer, "backend", "agent"))
            switched = bool(getattr(answer, "switched", False))
            self._events.put((turn_id, BrainStart(backend, switched)))
            self._events.put((turn_id, BrainText(text)))
            self._events.put((turn_id, BrainDone(text, backend, switched, True)))
        except Exception as exc:
            log.exception("brain worker failed")
            if not cancel.is_set():
                self._events.put((turn_id, BrainError(str(exc))))

    # ------------------------------------------------------------------ brain events

    def _on_brain_start(self, event: BrainStart) -> None:
        log.info("brain backend=%s switched=%s", event.backend, event.switched)
        if event.switched:
            self._announcement = personality.random_line("local_fallback")
            self._reply_state = State.SPEAKING
            self._enqueue(self._announcement)

    def _on_brain_text(self, event: BrainText) -> None:
        self._reply_buffer += event.text
        sentences, remainder = pop_sentences(self._reply_buffer)
        self._reply_buffer = remainder
        for sentence in sentences:
            self._enqueue(sentence)
        if sentences:
            self._reply_state = State.SPEAKING
            self.bus.set_state(State.SPEAKING)

    def _on_brain_done(self, event: BrainDone) -> None:
        self._brain_active = False
        full = (event.text or "").strip()

        remainder = self._reply_buffer.strip()
        if remainder:
            self._enqueue(remainder)
            self._reply_buffer = ""

        spoken = f"{self._announcement} {full}".strip() if full else self._announcement
        if spoken:
            self.bus.say(spoken)
            self._reply_state = State.SPEAKING
        self._reply_remembered = bool(event.complete)

        if not self._player_busy():
            self._on_playback_idle()

    def _on_brain_error(self, event: BrainError) -> None:
        self._brain_active = False
        log.error("brain stream error: %s", event.message)
        self.bus.fail(event.message)
        if not self._partial_text():
            canned = personality.random_line("cant_think")
            self.bus.say(canned)
            self._reply_state = State.SPEAKING
            self._enqueue(canned)
            self._reply_remembered = True
        if not self._player_busy():
            self._on_playback_idle()

    # ------------------------------------------------------------------ playback events

    def _on_playback_event(self, event: PlaybackEvent) -> None:
        self._events.put((None, event))

    def _on_playback(self, event: PlaybackEvent) -> None:
        if event.kind == "started":
            self.bus.set_state(State.SPEAKING)
        elif event.kind == "spoken":
            self._spoken_parts.append(event.text)
        elif event.kind == "error":
            log.warning("TTS error: %s", event.message)
        elif event.kind == "idle":
            self._on_playback_idle()

    def _on_playback_idle(self) -> None:
        if self._brain_active:
            self.bus.set_state(State.THINKING)
            return

        partial = self._partial_text()
        if self._current_user and partial and not self._reply_remembered:
            record = getattr(self._agent, "record_turn", None)
            if callable(record):
                record(self._current_user, partial)
            self._reply_remembered = True

        self._current_user = ""
        self._spoken_parts = []
        self._reply_buffer = ""
        self._announcement = ""
        self._settle_now()

    # ------------------------------------------------------------------ helpers

    def _interrupt(self) -> None:
        log.info("barge-in: stopping playback and cancelling turn %s", self._active_turn)
        if self._brain_cancel is not None:
            self._brain_cancel.set()
        self._brain_active = False
        self._active_turn = 0

        if self._player is not None:
            self._player.stop()

        partial = self._partial_text()
        if self._current_user and partial and not self._reply_remembered:
            record = getattr(self._agent, "record_turn", None)
            if callable(record):
                record(self._current_user, partial)
            self._reply_remembered = True

        self._current_user = ""
        self._spoken_parts = []
        self._reply_buffer = ""
        self._announcement = ""
        self.bus.interrupt("barge-in")
        self.bus.set_state(State.LISTENING if self.conversation_active else State.IDLE)

    def _player_busy(self) -> bool:
        return bool(self._player is not None and getattr(self._player, "is_busy", False))

    def _partial_text(self) -> str:
        return " ".join(
            part for part in self._spoken_parts if part and part != self._announcement
        ).strip()

    def _enqueue(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if self._player is None:
            log.debug("no speech player; dropping %r", text)
            return
        self._player.enqueue(text)

    def _settle_now(self) -> None:
        if self.conversation_active:
            self.bus.set_state(State.LISTENING)
        else:
            self.bus.set_state(_settle(self._reply_state))

    def _resting_state(self) -> None:
        self.bus.set_state(State.LISTENING if self.conversation_active else State.IDLE)


def _settle(state: State) -> State:
    """Transient states fall back to IDLE; HAPPY/SLEEPY are kept."""
    if state in (State.LISTENING, State.THINKING, State.SPEAKING):
        return State.IDLE
    return state
