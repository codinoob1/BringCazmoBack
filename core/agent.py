"""The Gemini brain: history, whitelisted function calling, graceful failure.

Design rules taken from the spec:

* Only this module talks to the network. ``ask()`` runs on a worker thread and
  reports through the :class:`~core.events.Bus`; it never touches Qt widgets.
* Gemini 3.6 Flash rejects ``temperature``, ``top_p``, ``top_k`` and
  prefilled model turns, so they are never sent. Tone comes from the system
  prompt in :mod:`core.personality`.
* The model may only call tools that ``tools.registry`` declares, and
  ``registry.dispatch`` re-checks the whitelist. This module never builds a
  shell string.
* ``db`` and ``tools`` are optional at import time: they are loaded lazily,
  so ``import core.agent`` works today and history starts working the moment
  ``db/database.py`` exists.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from core import personality
from core.events import Bus, State

log = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.6-flash"
DEFAULT_HISTORY_TURNS = 6
DEFAULT_MAX_TOOL_ROUNDS = 3


class AgentError(RuntimeError):
    """A recoverable brain failure; the caller answers with a canned line."""


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Everything the agent needs to know; filled from config.py or env."""

    api_key: str | None = None
    model: str = DEFAULT_MODEL
    history_turns: int = DEFAULT_HISTORY_TURNS
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS
    vertexai: bool = False
    project: str | None = None
    location: str | None = None


def load_config() -> AgentConfig:
    """Read ``config.py`` when present, then fall back to environment vars."""
    try:
        import config as config_module  # local project module, optional
    except Exception:  # pragma: no cover - config.py is created by the app owner
        config_module = None

    def pick(name: str, default=None):
        if config_module is not None and hasattr(config_module, name):
            return getattr(config_module, name)
        return os.getenv(name, default)

    def as_int(value, fallback: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return fallback

    def as_bool(value, fallback: bool = False) -> bool:
        if value is None:
            return fallback
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    api_key = pick("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return AgentConfig(
        api_key=api_key,
        model=pick("GEMINI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL,
        history_turns=as_int(pick("HISTORY_TURNS", DEFAULT_HISTORY_TURNS), DEFAULT_HISTORY_TURNS),
        max_tool_rounds=as_int(pick("MAX_TOOL_ROUNDS", DEFAULT_MAX_TOOL_ROUNDS), DEFAULT_MAX_TOOL_ROUNDS),
        vertexai=as_bool(pick("GEMINI_VERTEXAI", False)),
        project=pick("GOOGLE_CLOUD_PROJECT"),
        location=pick("GOOGLE_CLOUD_LOCATION"),
    )


class Agent:
    """Conversation with Gemini plus the rolling history.

    ``db`` and ``registry`` may be injected (handy for tests). When omitted
    they are imported lazily from ``db.database`` and ``tools.registry``.
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        bus: Bus | None = None,
        db=None,
        registry=None,
    ) -> None:
        self.config = config or load_config()
        self.bus = bus
        self._db = db
        self._registry = registry
        self._client = None
        self._history: list[tuple[str, str]] = []
        self._history_loaded = False

    # ------------------------------------------------------------------ public API

    def ask(self, text: str) -> str:
        """Answer ``text`` and return the reply. Safe to call off the Qt thread.

        Never raises: every failure becomes an in-character fallback line so
        the conversation keeps going.
        """
        text = (text or "").strip()
        if not text:
            return ""

        self._set_state(State.THINKING)
        try:
            reply = self._ask_gemini(text)
        except AgentError as exc:
            log.warning("agent unavailable: %s", exc)
            self._fail(str(exc))
            reply = personality.random_line("cant_think")
        except Exception as exc:  # network, quota, malformed response
            log.exception("agent call failed")
            self._fail(f"{type(exc).__name__}: {exc}")
            reply = personality.random_line("cant_think")

        reply = reply.strip() or personality.random_line("cant_think")
        self._remember(text, reply)
        if self.bus is not None:
            self.bus.reply_text.emit(reply)
        return reply

    def reset_history(self) -> None:
        """Forget the in-memory conversation (does not delete the database)."""
        self._history.clear()
        self._history_loaded = True

    def shutdown(self) -> None:
        """Drop the SDK client."""
        self._client = None

    # ------------------------------------------------------------------ internals

    def _ask_gemini(self, text: str) -> str:
        genai, types = self._import_genai()
        client = self._get_client(genai)

        contents = self._build_contents(types, text)
        config = types.GenerateContentConfig(
            system_instruction=personality.system_prompt(),
            tools=self._build_tools(types),
        )

        response = client.models.generate_content(
            model=self.config.model,
            contents=contents,
            config=config,
        )

        for _ in range(self.config.max_tool_rounds):
            calls = self._function_calls(response)
            if not calls:
                break

            candidate = response.candidates[0]
            contents.append(candidate.content)

            parts = []
            for call in calls:
                args = dict(call.args or {})
                result = self._dispatch(call.name, args)
                if self.bus is not None:
                    self.bus.tool_invoked.emit(call.name, args)
                parts.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response={"result": result},
                    )
                )
            contents.append(types.Content(role="user", parts=parts))

            response = client.models.generate_content(
                model=self.config.model,
                contents=contents,
                config=config,
            )

        reply = (getattr(response, "text", None) or "").strip()
        if not reply:
            raise AgentError("model returned no text")
        return reply

    def _import_genai(self):
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise AgentError("google-genai is not installed") from exc
        return genai, types

    def _get_client(self, genai):
        if self._client is not None:
            return self._client
        if not self.config.api_key:
            raise AgentError("GEMINI_API_KEY is not set")

        if self.config.vertexai:
            self._client = genai.Client(
                vertexai=True,
                project=self.config.project,
                location=self.config.location,
            )
        else:
            self._client = genai.Client(api_key=self.config.api_key)
        return self._client

    def _build_contents(self, types, text: str) -> list:
        contents = []
        for user_text, reply in self._recent_history():
            contents.append(types.Content(role="user", parts=[types.Part(text=user_text)]))
            contents.append(types.Content(role="model", parts=[types.Part(text=reply)]))
        contents.append(types.Content(role="user", parts=[types.Part(text=text)]))
        return contents

    def _build_tools(self, types):
        registry = self._load_registry()
        declarations = getattr(registry, "TOOL_DECLARATIONS", None) if registry else None
        if not declarations:
            return None

        converted = []
        for declaration in declarations:
            if isinstance(declaration, types.FunctionDeclaration):
                converted.append(declaration)
            else:
                converted.append(types.FunctionDeclaration(**declaration))
        return [types.Tool(function_declarations=converted)]

    def _dispatch(self, name: str, args: dict) -> str:
        registry = self._load_registry()
        if registry is None or not hasattr(registry, "dispatch"):
            return personality.random_line("tool_failed")
        try:
            return str(registry.dispatch(name, args))
        except Exception:
            log.exception("tool %s failed", name)
            return personality.random_line("tool_failed")

    @staticmethod
    def _function_calls(response) -> list:
        calls = []
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return calls
        content = getattr(candidates[0], "content", None)
        for part in getattr(content, "parts", None) or []:
            call = getattr(part, "function_call", None)
            if call is not None and getattr(call, "name", None):
                calls.append(call)
        return calls

    def _recent_history(self) -> list[tuple[str, str]]:
        if self._history_loaded:
            return self._history[-self.config.history_turns :]

        self._history_loaded = True
        database = self._load_db()
        loader = getattr(database, "recent_turns", None) if database else None
        if callable(loader):
            try:
                turns = loader(self.config.history_turns)
                self._history = [(str(u), str(r)) for u, r in turns if u and r]
            except Exception:
                log.exception("could not load conversation history")
                self._history = []
        return self._history[-self.config.history_turns :]

    def _remember(self, user_text: str, reply: str) -> None:
        self._recent_history()  # seed from the database before appending
        self._history.append((user_text, reply))
        del self._history[: -self.config.history_turns]

        database = self._load_db()
        saver = getattr(database, "add_turn", None) if database else None
        if callable(saver):
            try:
                saver(user_text, reply)
            except Exception:
                log.exception("could not save conversation turn")

    def _load_db(self):
        if self._db is not None:
            return self._db
        try:
            from db import database
        except Exception:
            return None
        self._db = database
        return database

    def _load_registry(self):
        if self._registry is not None:
            return self._registry
        try:
            from tools import registry
        except Exception:
            return None
        self._registry = registry
        return registry

    def _set_state(self, state: State) -> None:
        if self.bus is not None:
            self.bus.set_state(state)

    def _fail(self, message: str) -> None:
        if self.bus is not None:
            self.bus.error.emit(message)
