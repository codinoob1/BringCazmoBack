"""The Ollama fallback brain.

Gemini is the primary brain. When both Gemini models are unavailable, Cazmo
falls back to a local Ollama model so the conversation can keep going without
the network. This module deliberately uses only the standard library: no SDK,
no Qt, no background thread of its own.

Ollama's ``/api/chat`` endpoint accepts the same system prompt and six-turn
history as Gemini. Requests use ``stream: false`` and ``think: false``; if an
older Ollama build rejects the ``think`` field, the request is retried once
without it.
"""

from __future__ import annotations

import json
import logging
import socket
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable

from config import (
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TEMPERATURE,
    OLLAMA_TIMEOUT_S,
    OLLAMA_URL,
)

log = logging.getLogger(__name__)

DEFAULT_URL = OLLAMA_URL or "http://127.0.0.1:11434"
DEFAULT_MODEL = OLLAMA_MODEL or "gemma4:e4b"

Transport = Callable[[str, dict, float], dict]


class LocalBrainError(RuntimeError):
    """Ollama is unavailable, the model is missing, or the reply is empty."""


class LocalBrain:
    """Small synchronous client for one local Ollama model."""

    def __init__(
        self,
        *,
        url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        timeout_s: float = OLLAMA_TIMEOUT_S,
        keep_alive: str | None = OLLAMA_KEEP_ALIVE,
        temperature: float = OLLAMA_TEMPERATURE,
        num_predict: int = OLLAMA_NUM_PREDICT,
        think: bool | None = False,
        transport: Transport | None = None,
    ) -> None:
        self.url = (url or DEFAULT_URL).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.timeout_s = float(timeout_s)
        self.keep_alive = keep_alive
        self.temperature = float(temperature)
        self.num_predict = int(num_predict)
        self.think = think
        self._transport = transport or _post_json

    def ask(
        self,
        text: str,
        *,
        system_prompt: str,
        history: Iterable[tuple[str, str]] = (),
    ) -> str:
        """Ask the local model and return its reply text.

        Raises :class:`LocalBrainError` for every failure so the caller can
        decide whether to use the canned line.
        """
        text = (text or "").strip()
        if not text:
            raise LocalBrainError("empty prompt")

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for user_text, assistant_text in history:
            user_text = str(user_text or "").strip()
            assistant_text = str(assistant_text or "").strip()
            if not user_text or not assistant_text:
                continue
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": text})

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
            },
        }
        if self.keep_alive:
            payload["keep_alive"] = self.keep_alive
        if self.think is not None:
            payload["think"] = bool(self.think)

        endpoint = f"{self.url}/api/chat"
        try:
            data = self._transport(endpoint, payload, self.timeout_s)
        except LocalBrainError as exc:
            # Ollama versions before thinking support reject ``think``. Retry
            # once without it instead of failing the whole fallback chain.
            if self.think is not None and "think" in str(exc).lower():
                log.info("Ollama rejected the think field; retrying without it")
                retry_payload = dict(payload)
                retry_payload.pop("think", None)
                data = self._transport(endpoint, retry_payload, self.timeout_s)
            else:
                raise

        reply = self._extract_reply(data)
        log.info("local brain replied in %s", self.model)
        return reply

    @staticmethod
    def _extract_reply(data) -> str:
        if not isinstance(data, dict):
            raise LocalBrainError("Ollama returned an unexpected response")
        if data.get("error"):
            raise LocalBrainError(f"Ollama error: {data['error']}")
        message = data.get("message")
        if not isinstance(message, dict):
            raise LocalBrainError("Ollama response has no message")
        reply = str(message.get("content") or "").strip()
        if not reply:
            raise LocalBrainError("Ollama returned no text")
        return reply


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    """POST ``payload`` to ``url`` and decode one JSON object."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = _http_error_detail(exc)
        model = payload.get("model", "?")
        if exc.code == 404:
            raise LocalBrainError(
                f"Ollama model '{model}' is not available; run 'ollama pull {model}'"
            ) from exc
        raise LocalBrainError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            raise LocalBrainError(
                f"Ollama timed out after {timeout:.0f}s at {url}"
            ) from exc
        raise LocalBrainError(f"could not reach Ollama at {url}: {reason}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise LocalBrainError(f"Ollama timed out after {timeout:.0f}s at {url}") from exc
    except OSError as exc:
        raise LocalBrainError(f"could not reach Ollama at {url}: {exc}") from exc

    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LocalBrainError("Ollama returned invalid JSON") from exc
    if not isinstance(decoded, dict):
        raise LocalBrainError("Ollama returned a non-object JSON response")
    return decoded


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", "replace")
    except Exception:
        return str(exc)
    try:
        decoded = json.loads(raw)
        if isinstance(decoded, dict):
            raw = str(decoded.get("error") or decoded)
    except json.JSONDecodeError:
        pass
    detail = " ".join(raw.split())
    return detail[:300] or str(exc)
