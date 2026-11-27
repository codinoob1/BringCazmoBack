# Cazmo 👀

> *Small size. Big heart. Now living on your computer.*

![Cazmo on the desktop](docs/screenshot.png)

---

## Why Cazmo exists

Anki is gone.

The company closed its doors in 2019, and a lot of little robots went quiet on a lot of desks. The ones you can still find are expensive, and a real robot companion is not something everyone can afford.

But if you ever owned a Cozmo, you know what made it special was never the treads or the motors. It was the **eyes**. Two glowing rectangles that looked at you, blinked, got excited when you came home, and sulked a little when you ignored them. Somehow that was enough to make a desk feel less empty.

So Cazmo is just that: the eyes, the personality, and the feeling that someone is there. No robot required, no price tag, and it never runs out of battery. It lives on your screen, watches the corner of your desktop, and gets happy when you come back.

*In memory of Anki, and of Cozmo, who taught a lot of us that a pair of eyes can have a whole personality.*

---

## What it is

Cazmo is a small desktop companion for Linux, written in Python. A pair of floating eyes sits in the corner of your screen. Over time, you'll talk to it, it will answer in character, it will open apps and websites for you, and it will notice when you're having a rough coding day.

It is **not** trying to be Jarvis. It's less flashy and more personality.

## Where it is right now

Cazmo is being built in the open, step by step. Here's the honest status:

- [x] **M1: The eyes.** Transparent, frameless, always-on-top window. Eyes that blink, glance around, breathe, and show moods: idle, listening, thinking, speaking, happy, sleepy, and sad.
- [ ] **M2: Wake word.** Say "hey Cazmo" and the eyes perk up.
- [ ] **M3: Voice in, brain, voice out.** Speech to text, Gemini for thinking, local text to speech.
- [ ] **M4: Tools.** Open apps, open websites, search the web (a strict whitelist, no raw shell).
- [ ] **M5: Memory.** A local SQLite database so Cazmo remembers you across restarts.
- [ ] **M6: Living in the background.** System tray, mute, and starting at login.

Then, once the basics feel solid:

- [ ] **Proactive Cazmo.** It notices failed commands and repeated errors, and speaks up on its own.
- [ ] **Moods and attitude.** Playful, sarcastic, and caring modes (and yes, it will say "WTF, why did you do that?" when it has a reason).
- [ ] **"Why not share your screen with me?"** A gentle offer when you're stuck.
- [ ] **A face to read.** Optional live camera through Gemini, so it can react to your expression.

## Try the eyes

```bash
git clone <your-repo-url> cazmo
cd cazmo
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

On GNOME with Wayland, run it through XWayland so the window can stay on top and be placed where you want it:

```bash
QT_QPA_PLATFORM=xcb python main.py
```

**Controls.** Click the eyes once, then:

| Key | Mood |
|---|---|
| `1` | idle |
| `2` | listening |
| `3` | thinking |
| `4` | speaking |
| `5` | happy |
| `6` | sleepy |
| `7` | sad |
| `Esc` | quit |

You can drag the card anywhere on your screen.

## How it's built

```
cazmo/
├── main.py            # starts Qt and the overlay
├── core/
│   └── events.py      # the moods and the "bus" everything talks through
└── ui/
    ├── eye.py         # drawing + animation (blink, glance, glow, tilt)
    └── overlay.py     # the transparent always-on-top window
```

The important idea is the **bus**. Voice, thinking and the UI never touch each other directly. Anything that wants Cazmo to feel something just emits a mood on the bus (`bus.state_changed.emit("happy")`), and the eyes react. That keeps the eyes pretty and simple, and it means the voice and brain can be built and tested separately.

Every mood is just a handful of numbers in `PRESETS`:

| Number | What it does |
|---|---|
| `open` | How open the eyes are (0 shut, 1 wide) |
| `scale` | Overall eye size |
| `look` | Where the eyes point |
| `smile` | Round eyes (0) to happy ^ ^ (1) |
| `tilt` | Eyelid slant: positive droops the outer corners (sad), negative droops the inner corners (angry) |

Want a new feeling? Add a line, add a key, and watch it appear.

## Stack

Python 3 · PyQt6 for the eyes · openWakeWord, faster-whisper and Piper for local speech (planned) · Gemini through the `google-genai` SDK for the brain (planned) · SQLite for memory (planned)

Speech stays on your machine. Only the transcribed text (and, if you opt in later, screen or camera frames) goes to the cloud brain.

## Promises Cazmo makes

A companion is only worth having if it's a good one:

- **It never runs raw shell commands.** It can only use a short list of tools you approved.
- **It won't nag.** Unprompted comments will have cooldowns, and "Cazmo, be quiet" will always work, instantly.
- **Its senses are opt-in.** Screen and camera are off unless you turn them on, always with a visible indicator, and frames are never stored by default.
- **It only teases when you're okay.** If you're clearly frustrated, it gets kind, not sarcastic.

## Not affiliated

Cazmo is an independent fan project made with love. It is not affiliated with, endorsed by, or connected to Anki, Digital Dream Labs, or the Cozmo product. "Cozmo" belongs to its owners; Cazmo is just a small thank-you to the little robot that inspired it.

## License

To be decided.

---

*Made by Sahil. If you ever had a Cozmo, I hope this feels a little like seeing an old friend.*
