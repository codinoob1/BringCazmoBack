"""The shared contract between every Cazmo subsystem.

There is exactly one :class:`Bus` instance per process. Workers (voice,
brain, tools) emit on it; Qt delivers queued connections on the thread that
owns the receiving widget, so no background thread ever touches a QWidget.

``State`` is a ``StrEnum`` on purpose. The eye widget can compare either
``state == State.IDLE`` or ``state == "idle"``, and both are true, so the
overlay may pass ``State`` members (from the bus) or plain strings (from its
dev keymap) into the same ``set_state`` method.
"""

from __future__ import annotations

from enum import StrEnum

from PyQt6.QtCore import QObject, pyqtSignal


class State(StrEnum):
    """Everything the eyes can express in Phase 1."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    HAPPY = "happy"
    SLEEPY = "sleepy"
    SAD = "sad"


class Bus(QObject):
    """Single event hub, created once on the Qt main thread.

    Signal payloads are deliberately narrow:

    * ``state_changed`` -- a :class:`State` member, for the overlay.
    * ``user_text``     -- the transcript that produced the reply.
    * ``reply_text``    -- the final spoken reply (log it, speak it).
    * ``tool_invoked``  -- ``(name, args)`` for every whitelisted tool call.
    * ``interrupted``   -- barge-in reason; the overlay can react without
      knowing anything about the voice threads.
    * ``error``         -- human-readable text, never a traceback.
    """

    state_changed = pyqtSignal(object)  # State
    user_text = pyqtSignal(str)
    reply_text = pyqtSignal(str)
    tool_invoked = pyqtSignal(str, dict)
    interrupted = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._state = State.IDLE

    @property
    def state(self) -> State:
        """The last state that was published."""
        return self._state

    def set_state(self, state: State | str) -> None:
        """Publish a state change. Accepts the enum or its string value."""
        state = State(state)
        self._state = state
        self.state_changed.emit(state)

    def heard(self, text: str) -> None:
        """Publish a transcript."""
        self.user_text.emit(str(text))

    def say(self, text: str) -> None:
        """Publish a reply for TTS and the log."""
        self.reply_text.emit(str(text))

    def tool_used(self, name: str, args: dict | None = None) -> None:
        """Publish that a whitelisted tool ran."""
        self.tool_invoked.emit(str(name), dict(args or {}))

    def interrupt(self, reason: str = "barge-in") -> None:
        """Publish that the current reply was cut off."""
        self.interrupted.emit(str(reason))

    def fail(self, message: str) -> None:
        """Publish a recoverable error without crashing the app."""
        self.error.emit(str(message))
