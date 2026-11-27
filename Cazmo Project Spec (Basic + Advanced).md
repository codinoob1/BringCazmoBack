# Cazmo: Project Spec (Basic + Advanced)

A desktop AI companion with Cozmo-style floating eyes and a real personality. Think Jarvis, but less flashy and more character. Python, runs in the background on Linux.

## 0. Instructions for AI agents working on this repo

- Build **Phase 1 (Basic) completely** before touching anything in Phase 2 (Advanced).
- Work milestone by milestone. Each milestone has acceptance criteria; do not move on until they pass.
- **Never let the LLM run raw shell strings.** Only whitelisted tools in `tools/registry.py` may execute.
- Qt owns the main thread. Voice, LLM, and TTS run in background threads and talk to the UI only through Qt signals.
- Keep every OS-specific action (open app, open URL) behind one function per action so Windows support can be added later.
- Secrets live in `.env` only. Never commit `.env` or `data/cazmo.db`.
- Keep modules small and single-purpose. Ask the human before changing the folder structure.

## 1. Decided stack

| Part | Choice | Runs on |
| --- | --- | --- |
| Language | Python 3.11+ | n/a |
| Eyes overlay | PyQt6 (transparent, frameless, always-on-top) | GPU/CPU, negligible |
| Wake word | openWakeWord (custom "hey Cazmo" model) | CPU |
| Speech to text | faster-whisper, `small` or `base`, int8 | RTX 4050 (about 1GB VRAM) or CPU |
| Brain | Gemini API on Google Cloud, model gemini-3.6-flash, via `google-genai` SDK, with function calling | Cloud |
| Voice | Piper TTS | CPU |
| Database | SQLite (`sqlite3` from the standard library) | Local file |
| Background run | systemd user service | Linux |

### Gemini setup (the brain)

Cazmo thinks with the Gemini API on Google Cloud, called through the `google-genai` Python SDK. Only the brain is in the cloud; wake word, speech to text, and voice stay local. As of 2026-11-20:

- **Key:** `GEMINI_API_KEY` in `.env`. If the human's key comes from a Vertex AI project instead of an AI Studio key, create the client with `vertexai=True` plus project and location; nothing else in the code changes.
- **Chat model:** `gemini-3.6-flash`, pinned in `config.py` as `GEMINI_MODEL`. Google's [model list](https://ai.google.dev/gemini-api/docs/models) also shows a newer Gemini 3.7 Flash, so check it before starting and bump the pin on purpose. Do not use `-latest` aliases, since behavior can shift without warning.
- **Cheaper option:** `gemini-3.5-flash-lite` for short chatty replies if cost or latency matters.
- **Live API (Phase 2, A6):** a separate real-time model for voice and video. Google lists `gemini-3.1-flash-live`; confirm the exact id when A6 starts.
- **Parameters:** Gemini 3.6 Flash and 3.5 Flash-Lite reject `temperature`, `top_p`, `top_k`, and prefilled model turns ([API changes](https://ai.google.dev/gemini-api/docs/latest-model#api-changes-and-parameter-updates)). Do not send them; shape the tone with the system prompt.
- **Privacy:** what Gemini receives is the transcribed text, and in Phase 2 screen or camera frames when the human turns them on.
- **Offline or API error:** Cazmo says a short in-character "can't think right now" line and still handles fast-path phrases and whitelisted tools locally.

**Open decisions (ask the human):**

1. Windows access to the DB: dual boot with a shared partition, a second Windows machine, or just viewing the file? Plain SQLite covers all three at this stage. Do not sync the live DB file through cloud drives while Cazmo is running.
2. Wayland or X11, and which desktop environment? This decides how click-through overlay windows are done.

---

## 2. Phase 1: Basic (get this working first)

### What Phase 1 does

- Eyes float on the screen: idle, blink, look around, listening, thinking, speaking, happy, sleepy.
- Say **"hey Cazmo"** and the eyes react and Cazmo answers in character (for example "Hmm, so what are we doing today?").
- Say **"I'm back"** and Cazmo plays the happy-eyes animation and says a random welcome line. This uses the fast path with no LLM call.
- Ask for simple actions and Cazmo does them: open an app, open a website, search the web.
- Cazmo keeps a rolling memory of the conversation and logs everything it does in a local SQLite database.
- It runs in the background and starts on login.

### Milestones

**M1: Eyes on screen**

- Transparent, frameless, always-on-top window with eyes drawn on a canvas.
- States: idle, blink, look around, happy, sleepy. Random blink and glance timing.
- Keyboard keys to switch states for testing.
- *Done when:* eyes float over other windows, animate smoothly, and every state can be triggered by key.

**M2: Wake word**

- Always-on mic loop with openWakeWord.
- *Done when:* saying "hey Cazmo" switches the eyes to listening, with no false triggers during normal talking or music over a few minutes.

**M3: Speech in, brain, speech out**

- Record after the wake word, stop on silence, transcribe with faster-whisper.
- Fast-path router: phrases like "I'm back" are matched locally and answered with a random canned line plus the happy animation.
- Everything else goes to Gemini with the personality system prompt and the last 6 turns or so of history.
- Speak the reply with Piper while the eyes show speaking and thinking states.
- *Done when:* a full spoken round trip works, and the "I'm back" fast path answers in under about a second.

**M4: Tools**

- Whitelisted tools declared to Gemini as function declarations: `open_app(name)`, `open_url(url)`, `search_web(query)`.
- `open_app` should only open apps from a configured allowlist.
- *Done when:* "open Firefox" and "search for X" work by voice, and an unlisted request is refused politely in character.

**M5: Database**

- SQLite file at `data/cazmo.db` in WAL mode, with `check_same_thread=False`.
- Tables:
  - `conversations`: timestamp, user text, Cazmo reply.
  - `memories`: facts about the user (key, value, created\_at).
  - `events`: timestamp, type (wake, tool\_call, app\_open, etc.), details. This table feeds Phase 2.
  - `settings`: quiet mode, volume, mood, cooldown timestamps.
- History for Gemini is loaded from `conversations` on startup so Cazmo remembers across restarts.
- *Done when:* restarting Cazmo keeps recent context, and the DB opens in DB Browser for SQLite on Windows.

**M6: Background service and polish**

- systemd user service with auto-restart, plus a system tray icon with Quit and Mute.
- Voice command "Cazmo, quiet for an hour" works instantly.
- Personality polish: random glances, sleepy eyes after idle, happy eyes on return.
- *Done when:* Cazmo starts at login, survives a crash, and can be silenced by voice or tray.

### Phase 1 file structure

```
cazmo/
├── main.py                  # starts Qt + background threads
├── config.py                # paths, model names, allowlists
├── .env                     # GEMINI_API_KEY (never commit)
├── .gitignore
├── requirements.txt
├── README.md
├── core/
│   ├── events.py            # state enum + Qt signals (IDLE, LISTENING, THINKING, SPEAKING, HAPPY, SLEEPY)
│   ├── router.py            # fast-path phrases -> canned replies, no LLM
│   ├── agent.py             # Gemini call + function calling + history
│   └── personality.py       # system prompt + canned line variations
├── voice/
│   ├── listener.py          # mic loop: wake word -> record -> stop on silence
│   ├── wakeword.py          # openWakeWord wrapper
│   ├── stt.py               # faster-whisper
│   └── tts.py               # Piper
├── ui/
│   ├── overlay.py           # transparent, frameless, always-on-top window
│   ├── eyes.py              # drawing + animation states
│   └── tray.py              # system tray: Mute, Quit
├── tools/
│   ├── registry.py          # whitelist + Gemini function declarations
│   ├── apps.py              # open_app (one function per OS action)
│   └── web.py               # open_url, search_web
├── db/
│   ├── database.py          # connect, create tables, helper functions
│   └── schema.sql
├── data/
│   └── cazmo.db             # gitignored
├── assets/
│   └── models/              # Piper voice, wake word model
├── tests/
│   ├── test_router.py
│   ├── test_tools.py
│   └── test_database.py
└── deploy/
    └── cazmo.service        # copy to ~/.config/systemd/user/
```

Service commands:

```bash
systemctl --user daemon-reload
systemctl --user enable --now cazmo
journalctl --user -u cazmo -f
systemctl --user restart cazmo
```

---

## 3. Phase 2: Advanced (only after Phase 1 is solid)

### What Phase 2 adds

Phase 1 is **reactive**: you speak, Cazmo answers. Phase 2 makes Cazmo **proactive**: it notices things and speaks up, argues back, and eventually sees you.

- **Argues back:** a specific reaction to what you just did ("WTF? Why did you do that?") based on logged events, never a random scripted complaint.
- **Frustration detection:** from your words ("ugh", "why isn't this working", swearing), loudness and pace, and repeated terminal errors. Cazmo responds with something like "Why not try sharing the screen with me?"
- **Activity awareness:** terminal watcher (failed commands, the same error repeated) and focused-app tracking.
- **Screen sharing:** on request or on offer, Cazmo sees the screen through Gemini.
- **Face and expression:** Gemini Live API with streaming video and audio, so Cazmo can react to your expression.
- **Moods:** playful, sarcastic, and caring modes. Sarcasm only when you are calm.

### Milestones

**A1: Activity watcher**

- Terminal hook (shell integration) that logs commands and exit codes into `events`.
- Focused-app tracker that logs app changes.
- *Done when:* `events` shows a readable timeline of commands, failures, and app switches.

**A2: Proactive engine with guardrails**

- Rules read from `events` and decide when Cazmo may speak.
- Cooldowns (no more than one unprompted comment every few minutes), a global mute, and per-trigger limits.
- *Done when:* Cazmo comments on a real event, then stays quiet for the cooldown, and "quiet for an hour" stops it instantly.

**A3: Frustration detection**

- Keyword and tone signals from the voice pipeline, combined with repeated terminal errors.
- Switches Cazmo into caring mode and offers screen sharing.
- *Done when:* repeating the same failing command three times triggers a helpful offer, and sarcasm is suppressed while frustrated.

**A4: Mood system**

- Mood state (playful, sarcastic, caring) stored in `settings`, chosen from context and recent events.
- Personality prompts per mood in `core/personality.py`.

**A5: Screen sharing**

- Capture on demand or after Cazmo's offer, send to Gemini, and answer about what is on screen.
- A visible indicator on the eyes while active. Nothing is stored unless the user asks.

**A6: Face and live stream**

- Gemini Live API session for video and audio, started only when the user says so.
- Camera on indicator in the eyes, easy off switch, frames never written to disk.
- *Done when:* Cazmo can react to your expression live, and turning it off stops all capture immediately.

### Phase 2 additions to the file structure

New files are marked `NEW`, changed files `EDIT`. Everything else stays as in Phase 1.

```
cazmo/
├── core/
│   ├── proactive.py         # NEW: rules engine, cooldowns, decides when to speak
│   ├── moods.py             # NEW: mood state machine
│   ├── frustration.py       # NEW: frustration signals from voice + terminal
│   ├── personality.py       # EDIT: per-mood prompts and reaction lines
│   └── agent.py             # EDIT: accepts screen/video context
├── senses/                  # NEW: everything Cazmo can perceive
│   ├── terminal_watcher.py  # reads command/exit-code events
│   ├── focus_watcher.py     # focused app tracking
│   ├── screen.py            # screenshot / screen share capture
│   ├── camera.py            # camera frames (opt-in only)
│   └── live_stream.py       # Gemini Live API session
├── voice/
│   └── tone.py              # NEW: loudness/pace analysis for frustration
├── ui/
│   ├── eyes.py              # EDIT: new expressions (annoyed, concerned, smug) + privacy indicators
│   └── indicators.py        # NEW: "screen on" / "camera on" markers
├── db/
│   ├── schema.sql           # EDIT: add mood_log, trigger_log tables
│   └── database.py          # EDIT
├── shell/                   # NEW
│   └── cazmo_hook.sh        # bash/zsh hook that reports commands + exit codes
└── tests/
    ├── test_proactive.py    # NEW: cooldown and mute tests
    └── test_frustration.py  # NEW
```

### Phase 2 rules that must hold

- **Cooldowns are mandatory.** A companion that interrupts constantly gets muted and deleted.
- **Reactions must be grounded.** Cazmo only says "why did you do that?" about an event it actually logged.
- **Camera and screen are opt-in**, always shown by a visible indicator, and not stored by default.
- **A quiet command always works**, instantly, in any mood.

---

## 4. Suggested split of work between agents

- **Agent A (UI):** M1, then the Phase 2 eye expressions and indicators.
- **Agent B (voice):** M2, M3 audio parts, then `tone.py`.
- **Agent C (brain and tools):** `agent.py`, `router.py`, `personality.py`, `tools/`.
- **Agent D (data and deploy):** `db/`, `deploy/`, `shell/`, tests.

The shared contract between all of them is `core/events.py` (states and signals) and the `events` table. Agree on those first, and agents can work in parallel without conflicts.
