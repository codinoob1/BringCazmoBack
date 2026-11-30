"""Cazmo's brain: Gemini first, Ollama second, a canned line last.

Design rules taken from the spec:

* Only this module talks to the network. ``ask()`` runs on a worker thread and
  reports through the :class:`~core.events.Bus`; it never touches Qt widgets.
* Gemini 3.x rejects ``temperature``, ``top_p``, ``top_k`` and prefilled model
  turns, so they are never sent. Tone comes from the system prompt in
  :mod:`core.personality`.
* M3 has no tools yet. The tool seam remains here so M4 can add a registry
  without changing the listener or the fallback chain.
* The SDK import is lazy: if ``google-genai`` is missing, the app can still
  fall back to Ollama instead of failing at import time.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass

import config as config_module
from config import (
    DEFAULT_HISTORY_TURNS,
    DEFAULT_MAX_TOOL_ROUNDS,
    DEFAULT_MODEL,
    GEMINI_FALLBACK_MODEL,
    GEMINI_THINKING_BUDGET,
    GEMINI_TIMEOUT_S,
    LOCAL_FALLBACK_ENABLED,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TEMPERATURE,
    OLLAMA_TIMEOUT_S,
    OLLAMA_URL,
)
from core import personality
from core.events import Bus, State

log = logging.getLogger(__name__)

# The Gemini API rejects a manually supplied deadline below 10 seconds.
MIN_GEMINI_TIMEOUT_S = 10.0


class AgentError(RuntimeError):
    """A recoverable brain failure."""


@dataclass(frozen=True, slots=True)
class BrainReply:
    """One answer plus where it came from.

    ``backend`` is ``"primary"``, ``"fallback"``, ``"local"`` or ``"none"``.
    ``switched`` is true only on the first local answer of an outage, so the
    listener can say the switch line exactly once.
    """

    text: str
    backend: str
    switched: bool = False


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Everything the agent needs to know; filled from config.py or env."""

    api_key: str | None = None
    model: str = DEFAULT_MODEL
    fallback_model: str | None = GEMINI_FALLBACK_MODEL
    history_turns: int = DEFAULT_HISTORY_TURNS
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS
    timeout_s: float = GEMINI_TIMEOUT_S
    thinking_budget: int | None = GEMINI_THINKING_BUDGET
    vertexai: bool = False
    project: str | None = None
    location: str | None = None
    local_enabled: bool = LOCAL_FALLBACK_ENABLED
    ollama_url: str = OLLAMA_URL or "http://127.0.0.1:11434"
    ollama_model: str = OLLAMA_MODEL or "gemma4:e4b"
    ollama_timeout_s: float = OLLAMA_TIMEOUT_S
    ollama_keep_alive: str | None = OLLAMA_KEEP_ALIVE
    ollama_temperature: float = OLLAMA_TEMPERATURE
    ollama_num_predict: int = OLLAMA_NUM_PREDICT


def load_config() -> AgentConfig:
    """Read ``config.py`` when present, then fall back to environment vars."""
    def pick(name: str, default=None):
        if hasattr(config_module, name):
            value = getattr(config_module, name)
            if value not in (None, ""):
                return value
        return os.getenv(name, default)

    def first(*values, default=None):
        for value in values:
            if value not in (None, ""):
                return value
        return default

    def as_int(value, fallback: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return fallback

    def as_optional_int(value, fallback: int | None) -> int | None:
        if value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "off"}):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return fallback

    def as_float(value, fallback: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return fallback

    def as_bool(value, fallback: bool = False) -> bool:
        if value is None:
            return fallback
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    api_key = first(
        pick("GEMINI_API_KEY"),
        pick("Cazmo_API"),
        os.getenv("GEMINI_API_KEY"),
        os.getenv("GEMINI_CAZMO_API"),
        os.getenv("GOOGLE_API_KEY"),
    )
    fallback_model = first(pick("GEMINI_FALLBACK_MODEL"), GEMINI_FALLBACK_MODEL)
    if str(fallback_model).strip().lower() in {"", "none", "off"}:
        fallback_model = None

    return AgentConfig(
        api_key=api_key,
        model=first(pick("GEMINI_MODEL"), pick("DEFAULT_MODEL"), DEFAULT_MODEL),
        fallback_model=fallback_model,
        history_turns=as_int(
            first(pick("HISTORY_TURNS"), pick("DEFAULT_HISTORY_TURNS")),
            DEFAULT_HISTORY_TURNS,
        ),
        max_tool_rounds=as_int(
            first(pick("MAX_TOOL_ROUNDS"), pick("DEFAULT_MAX_TOOL_ROUNDS")),
            DEFAULT_MAX_TOOL_ROUNDS,
        ),
        timeout_s=as_float(first(pick("GEMINI_TIMEOUT_S", GEMINI_TIMEOUT_S)), GEMINI_TIMEOUT_S),
        thinking_budget=as_optional_int(
            first(pick("GEMINI_THINKING_BUDGET", GEMINI_THINKING_BUDGET)),
            GEMINI_THINKING_BUDGET,
        ),
        vertexai=as_bool(pick("GEMINI_VERTEXAI", False)),
        project=pick("GOOGLE_CLOUD_PROJECT"),
        location=pick("GOOGLE_CLOUD_LOCATION"),
        local_enabled=as_bool(pick("LOCAL_FALLBACK_ENABLED", LOCAL_FALLBACK_ENABLED), LOCAL_FALLBACK_ENABLED),
        ollama_url=first(pick("OLLAMA_URL"), OLLAMA_URL, "http://127.0.0.1:11434"),
        ollama_model=first(pick("OLLAMA_MODEL"), OLLAMA_MODEL, "gemma4:e4b"),
        ollama_timeout_s=as_float(first(pick("OLLAMA_TIMEOUT_S", OLLAMA_TIMEOUT_S)), OLLAMA_TIMEOUT_S),
        ollama_keep_alive=pick("OLLAMA_KEEP_ALIVE", OLLAMA_KEEP_ALIVE),
        ollama_temperature=as_float(
            first(pick("OLLAMA_TEMPERATURE", OLLAMA_TEMPERATURE)),
            OLLAMA_TEMPERATURE,
        ),
        ollama_num_predict=as_int(
            first(pick("OLLAMA_NUM_PREDICT", OLLAMA_NUM_PREDICT)),
            OLLAMA_NUM_PREDICT,
        ),
    )


class Agent:
    """Conversation with Gemini plus the rolling history and local fallback."""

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
        self._local = None
        self._history: list[tuple[str, str]] = []
        self._history_loaded = False
        self._local_announced = False

    # ------------------------------------------------------------------ public API

    def ask(self, text: str) -> BrainReply:
        """Answer ``text`` and return the reply plus its backend.

        Safe to call off the Qt thread. Never raises: every failure becomes an
        in-character fallback line so the conversation keeps going. The
        listener owns the single ``reply_text`` emission.
        """
        text = (text or "").strip()
        if not text:
            return BrainReply("", "none", False)

        self._set_state(State.THINKING)
        failures: list[str] = []

        # 1. Primary Gemini model.
        try:
            reply = self._require_reply(self._ask_gemini(text, self.config.model))
        except Exception as exc:
            failures.append(f"{self.config.model}: {type(exc).__name__}: {exc}")
            log.warning("primary %s failed: %s", self.config.model, exc)
        else:
            self._local_announced = False
            log.info("primary %s answered", self.config.model)
            return self._finish(text, BrainReply(reply, "primary", False))

        # 2. Gemini fallback model, silently.
        fallback = self.config.fallback_model
        if fallback and fallback != self.config.model:
            try:
                reply = self._require_reply(self._ask_gemini(text, fallback))
            except Exception as exc:
                failures.append(f"{fallback}: {type(exc).__name__}: {exc}")
                log.warning("fallback %s failed: %s", fallback, exc)
            else:
                self._local_announced = False
                log.info("fallback %s answered", fallback)
                return self._finish(text, BrainReply(reply, "fallback", False))

        # 3. Local Ollama model.
        if self.config.local_enabled:
            try:
                reply = self._require_reply(self._ask_local(text))
            except Exception as exc:
                failures.append(
                    f"local {self.config.ollama_model}: {type(exc).__name__}: {exc}"
                )
                log.warning("local %s failed: %s", self.config.ollama_model, exc)
            else:
                switched = not self._local_announced
                self._local_announced = True
                log.info("local %s answered (announce switch: %s)", self.config.ollama_model, switched)
                return self._finish(text, BrainReply(reply, "local", switched))

        # 4. Canned line.
        message = "; ".join(failures) or "no brain configured"
        log.error("all brains failed: %s", message)
        self._fail(message)
        reply = personality.random_line("cant_think")
        return self._finish(text, BrainReply(reply, "none", False))

    def reset_history(self) -> None:
        """Forget the in-memory conversation (does not delete the database)."""
        self._history.clear()
        self._history_loaded = True

    def shutdown(self) -> None:
        """Drop the SDK client and local client."""
        self._client = None
        self._local = None

    # ------------------------------------------------------------------ internals

    def _finish(self, user_text: str, reply: BrainReply) -> BrainReply:
        final = (reply.text or "").strip() or personality.random_line("cant_think")
        self._remember(user_text, final)
        return BrainReply(final, reply.backend, reply.switched)

    @staticmethod
    def _require_reply(reply) -> str:
        text = str(reply or "").strip()
        if not text:
            raise AgentError("model returned no text")
        return text

    def _ask_gemini(self, text: str, model: str | None = None) -> str:
        model = model or self.config.model
        genai, types = self._import_genai()
        client = self._get_client(genai, types)

        contents = self._build_contents(types, text)
        config_kwargs = {"system_instruction": personality.system_prompt()}
        tools = self._build_tools(types)
        if tools:
            config_kwargs["tools"] = tools
        if self.config.thinking_budget is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.config.thinking_budget
            )
        config = types.GenerateContentConfig(**config_kwargs)

        response = client.models.generate_content(
            model=model,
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
                model=model,
                contents=contents,
                config=config,
            )

        reply = (getattr(response, "text", None) or "").strip()
        if not reply:
            raise AgentError(f"{model} returned no text")
        return reply

    def _ask_local(self, text: str) -> str:
        if self._local is None:
            from core.local_brain import LocalBrain

            self._local = LocalBrain(
                url=self.config.ollama_url,
                model=self.config.ollama_model,
                timeout_s=self.config.ollama_timeout_s,
                keep_alive=self.config.ollama_keep_alive,
                temperature=self.config.ollama_temperature,
                num_predict=self.config.ollama_num_predict,
            )
        return self._local.ask(
            text,
            system_prompt=personality.system_prompt(),
            history=self._recent_history(),
        )

    def _import_genai(self):
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise AgentError("google-genai is not installed") from exc
        return genai, types

    def _get_client(self, genai, types):
        if self._client is not None:
            return self._client
        if not self.config.api_key:
            raise AgentError("GEMINI_API_KEY is not set")

        timeout_s = max(MIN_GEMINI_TIMEOUT_S, self.config.timeout_s)
        if timeout_s != self.config.timeout_s:
            log.info(
                "raising Gemini deadline from %.1fs to the API minimum of %.1fs",
                self.config.timeout_s,
                MIN_GEMINI_TIMEOUT_S,
            )
        http_options = types.HttpOptions(
            timeout=int(timeout_s * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        log.info(
            "creating Gemini client (timeout=%.1fs, one attempt per model)",
            timeout_s,
        )
        if self.config.vertexai:
            self._client = genai.Client(
                vertexai=True,
                project=self.config.project,
                location=self.config.location,
                http_options=http_options,
            )
        else:
            self._client = genai.Client(
                api_key=self.config.api_key,
                http_options=http_options,
            )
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


# --------------------------------------------------------------------- cli


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )


def main(argv: list[str] | None = None) -> int:
    """Run one prompt through the fallback chain for a live smoke test."""
    parser = argparse.ArgumentParser(
        prog="python -m core.agent",
        description="Cazmo's Gemini -> Ollama fallback chain.",
    )
    parser.add_argument("--check", action="store_true", help="run one diagnostic prompt")
    parser.add_argument("--ask", metavar="TEXT", help="ask one prompt and print the backend")
    args = parser.parse_args(argv)

    if not args.check and not args.ask:
        parser.print_help()
        return 2

    _configure_logging()
    config = load_config()
    print(f"primary={config.model}")
    print(f"fallback={config.fallback_model or 'off'}")
    print(f"local={config.ollama_model if config.local_enabled else 'off'}")
    print(f"timeout={config.timeout_s:.1f}s thinking_budget={config.thinking_budget}")
    print(f"Gemini key: {'set' if config.api_key else 'missing'}")

    agent = Agent(config=config)
    prompt = args.ask or "Say hello in one short sentence."
    started = time.monotonic()
    reply = agent.ask(prompt)
    elapsed = time.monotonic() - started
    print(f"backend={reply.backend} switched={reply.switched} elapsed={elapsed:.2f}s")
    print(reply.text)
    agent.shutdown()
    return 0 if reply.backend != "none" else 1


if __name__ == "__main__":
    raise SystemExit(main())
