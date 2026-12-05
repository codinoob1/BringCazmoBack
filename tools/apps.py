"""Allowlisted desktop app launching for Cazmo.

Only the apps in :data:`AllowedApps` can be opened. Every OS branch builds an
argv list; nothing here ever uses ``shell=True``. This module is Qt-free and
network-free, so tests can monkeypatch :func:`subprocess.Popen` and never
launch a real application.

Contract used by ``tools.registry``::

    open_app(name) -> ToolResult
        ok=True   -> ``message`` is the exact confirmation to speak
                     (for example "Opening Firefox.")
        ok=False  -> ``reason`` is "not_allowed" or "failed"

The registry maps those reasons to its own in-character refusal/failure lines.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from difflib import SequenceMatcher

# Canonical name -> per-OS command. Values are argv lists, never shell strings.
AllowedApps: dict[str, dict[str, list[str]]] = {
    "terminal": {
        "Windows": ["cmd.exe"],
        "Linux": ["x-terminal-emulator"],
        "Darwin": ["Terminal"],
    },
    "firefox": {
        "Windows": [r"C:\Program Files\Mozilla Firefox\firefox.exe"],
        "Linux": ["firefox"],
        "Darwin": ["Firefox"],
    },
    "vs code": {
        "Windows": [r"C:\Program Files\Microsoft VS Code\Code.exe"],
        "Linux": ["code"],
        "Darwin": ["Visual Studio Code"],
    },
    "calude":{
        "Windows": [r"C:\Program Files\Calude\Calude.exe"],
        "Linux": ["calude"],
        "Darwin": ["Calude"],
    }
}

# Spoken names, not command names.
DISPLAY_NAMES: dict[str, str] = {
    "terminal": "the terminal",
    "firefox": "Firefox",
    "vs code": "VS Code",
    "calude": "Calude", 
}

# What a person (or Whisper) is likely to say -> canonical app name.
APP_ALIASES: dict[str, str] = {
    "terminal": "terminal",
    "console": "terminal",
    "shell": "terminal",
    "cmd": "terminal",
    "command prompt": "terminal",
    "firefox": "firefox",
    "fire fox": "firefox",
    "browser": "firefox",
    "web browser": "firefox",
    "mozilla": "firefox",
    "mozilla firefox": "firefox",
    "vs code": "vs code",
    "vscode": "vs code",
    "vs-code": "vs code",
    "code": "vs code",
    "visual studio code": "vs code",
    "codium": "vs code",
    "vscodium": "vs code",
    "Ai":"calude",
    "calude":"calude",
    "spotify":"spotify",
    "music":"spotify",
}

# Linux commands in preference order; the first one found on PATH wins. The
# flatpak/snap entries are best-effort: only the launcher itself is probed.
_LINUX_CANDIDATES: dict[str, tuple[list[str], ...]] = {
    "terminal": (
        ["x-terminal-emulator"],
        ["gnome-terminal"],
        ["konsole"],
        ["xfce4-terminal"],
        ["kitty"],
        ["alacritty"],
        ["xterm"],
    ),
    "firefox": (
        ["firefox"],
        ["firefox-esr"],
        ["flatpak", "run", "org.mozilla.firefox"],
        ["snap", "run", "firefox"],
    ),
    "vs code": (
        ["code"],
        ["codium"],
        ["flatpak", "run", "com.visualstudio.code"],
    ),
    "calude": (
        ["calude"],
        ["flatpak", "run", "com.calude.calude"],
    ),
    "spotify": (
        ["spotify"],
        ["flatpak", "run", "com.spotify.Client"],
        ["snap", "run", "spotify"], 
    ),
}

# ``open -a`` takes the .app display name, not the binary name.
_MAC_APP_NAMES: dict[str, str] = {
    "terminal": "Terminal",
    "firefox": "Firefox",
    "vs code": "Visual Studio Code",
    "calude": "Calude",
    "spotify": "Spotify",
}

# Fuzzy matching keeps STT slips such as "fire foz" working, while staying
# conservative enough that ordinary words do not become app names.
_FUZZY_CUTOFF = 0.86

# Leading verbs that may survive if a caller forgets to strip them.
_VERB_PREFIXES: tuple[str, ...] = ("open ", "launch ", "start ", "run ")

# Articles and possessives people put in front of an app name.
_NAME_PREFIXES: tuple[str, ...] = ("the ", "my ", "a ", "an ")


@dataclass(frozen=True, slots=True)
class ToolResult:
    """Outcome of one tool call, safe to hand back to the registry."""

    ok: bool
    message: str = ""
    reason: str = ""  # "not_allowed" | "failed"


def normalize_app(name: str) -> str | None:
    """Return the canonical app name for ``name``, or ``None``.

    Handles aliases, a leftover verb ("open firefox"), articles ("the
    terminal", "my browser") and small STT typos ("fire foz").
    """
    text = " ".join(str(name or "").lower().strip().split())
    for verb in _VERB_PREFIXES:
        if text.startswith(verb):
            text = text[len(verb) :].strip()
            break
    text = text.strip(" .,!?:;\"'")

    if not text:
        return None
    if text in APP_ALIASES:
        return APP_ALIASES[text]

    for prefix in _NAME_PREFIXES:
        if text.startswith(prefix):
            stripped = text[len(prefix) :].strip()
            if stripped in APP_ALIASES:
                return APP_ALIASES[stripped]

    best_key: str | None = None
    best_score = 0.0
    for key in APP_ALIASES:
        score = SequenceMatcher(None, text, key).ratio()
        if score > best_score:
            best_key, best_score = key, score
    if best_key is not None and best_score >= _FUZZY_CUTOFF:
        return APP_ALIASES[best_key]
    return None


def _which(argv: list[str]) -> bool:
    return bool(argv) and shutil.which(argv[0]) is not None


def _linux_argv(app: str) -> list[str] | None:
    for argv in _LINUX_CANDIDATES.get(app, ()):
        if _which(argv):
            return list(argv)
    return None


def _windows_argv(app: str) -> list[str] | None:
    argv = AllowedApps.get(app, {}).get("Windows")
    if not argv:
        return None
    # Full paths must exist; bare names (cmd.exe) are looked up on PATH.
    if os.path.exists(argv[0]) or shutil.which(argv[0]):
        return list(argv)
    return None


def _resolve(app: str) -> list[str] | None:
    """Return the argv to launch ``app`` on this OS, or ``None``."""
    system = platform.system()
    if system == "Linux":
        return _linux_argv(app)
    if system == "Darwin":
        mac_name = _MAC_APP_NAMES.get(app)
        return ["open", "-a", mac_name] if mac_name else None
    if system == "Windows":
        return _windows_argv(app)
    return None


def open_app(name: str) -> ToolResult:
    """Launch an allowlisted app.

    Never raises and never uses a shell. ``message`` is the line Cazmo speaks
    on success; on failure the caller uses ``reason`` to pick its own line.
    """
    app = normalize_app(name)
    if app is None:
        return ToolResult(False, reason="not_allowed")

    argv = _resolve(app)
    if not argv:
        return ToolResult(False, reason="failed")

    try:
        subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    except (OSError, ValueError):
        return ToolResult(False, reason="failed")

    return ToolResult(True, message=f"Opening {DISPLAY_NAMES.get(app, app)}.")


def close_app(name:str)->ToolResult:
    return  """plz code these area by tomorrow so i can get cazmo working as soon as possiabel """

__all__ = [
    "APP_ALIASES",
    "AllowedApps",
    "DISPLAY_NAMES",
    "ToolResult",
    "normalize_app",
    "open_app",
]
