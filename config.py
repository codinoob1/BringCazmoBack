"""Central settings for Cazmo.

Values are loaded once at startup. ``.env`` is preferred when it exists; the
existing ``env.env`` is kept as a development fallback so the app keeps working
without moving any files. Nothing in this module prints or logs secret values.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # keep the app importable without python-dotenv
    load_dotenv = None


_PROJECT_ROOT = Path(__file__).resolve().parent

# ``.env`` wins when both files exist because override=False and it is loaded
# first. Both paths are optional; environment variables still work on their own.
for _filename in (".env", "env.env"):
    _path = _PROJECT_ROOT / _filename
    if load_dotenv is not None and _path.is_file():
        load_dotenv(_path, override=False)


def _env(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# ------------------- Gemini configs -------------------
# ``GEMINI_CAZMO_API`` is the name already used in env.env; keep it as an alias.
GEMINI_API_KEY = _env( "GEMINI_CAZMO_API")
Cazmo_API = GEMINI_API_KEY

GEMINI_MODEL = _env("GEMINI_MODEL", default="gemini-3.8-flash")
GEMINI_FALLBACK_MODEL = _env("GEMINI_FALLBACK_MODEL", default="gemini-3.6-flash")
# Gemini rejects a manually supplied deadline below 10 s, even though the
# fallback chain only needs a short per-model attempt.
GEMINI_TIMEOUT_S = _float("GEMINI_TIMEOUT_S", 10.0)
GEMINI_THINKING_BUDGET = _int("GEMINI_THINKING_BUDGET", 0)
GEMINI_VERTEXAI = _bool("GEMINI_VERTEXAI", False)
GOOGLE_CLOUD_PROJECT = _env("GOOGLE_CLOUD_PROJECT")
GOOGLE_CLOUD_LOCATION = _env("GOOGLE_CLOUD_LOCATION")

HISTORY_TURNS = _int("HISTORY_TURNS", 6)
MAX_TOOL_ROUNDS = _int("MAX_TOOL_ROUNDS", 3)

# -------------------- voice pipeline ------------------
# Cazmo stays in conversation mode until "go to sleep"; these values control
# how much audio a single turn can contain and when a pause ends it.
SILENCE_TAIL_S = _float("SILENCE_TAIL_S", 1.0)
MAX_UTTERANCE_S = _float("MAX_UTTERANCE_S", 30.0)
PRE_ROLL_S = _float("PRE_ROLL_S", 0.6)
BARGE_IN_ONSET_BLOCKS = _int("BARGE_IN_ONSET_BLOCKS", 3)
AUDIO_DRAIN_S = _float("AUDIO_DRAIN_S", 0.4)
# After both Gemini models fail, skip them briefly so the next turns go
# straight to Ollama instead of waiting for the outage again.
GEMINI_COOLDOWN_S = _float("GEMINI_COOLDOWN_S", 60.0)

# Names kept for the agent module and for existing local code.
DEFAULT_MODEL = GEMINI_MODEL or "gemini-3.8-flash" or "gemini-3.5-flash-lite"
DEFAULT_HISTORY_TURNS = HISTORY_TURNS
DEFAULT_MAX_TOOL_ROUNDS = MAX_TOOL_ROUNDS

# -------------------- local brain ---------------------
LOCAL_FALLBACK_ENABLED = _bool("LOCAL_FALLBACK_ENABLED", True)
OLLAMA_URL = _env("OLLAMA_URL", default="http://127.0.0.1:11434")
OLLAMA_MODEL = _env("OLLAMA_MODEL", default="deepseek-r1:8b")
OLLAMA_TIMEOUT_S = _float("OLLAMA_TIMEOUT_S", 90.0)
OLLAMA_KEEP_ALIVE = _env("OLLAMA_KEEP_ALIVE", default="10m")
OLLAMA_NUM_PREDICT = _int("OLLAMA_NUM_PREDICT", 300)
OLLAMA_TEMPERATURE = _float("OLLAMA_TEMPERATURE", 0.7)
# ------------------------------------------------------
