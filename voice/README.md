# Voice Folder - Simple Guide

This folder lets Cazmo:

1. Hear you through the microphone.
2. Change audio into text.
3. Decide whether to answer locally or ask the AI.
4. Change Cazmo's text reply into speech.

The folder has three useful Python files:

- `listener.py` - microphone, recording, and the main voice flow.
- `stt.py` - speech to text (your voice -> words).
- `tts.py` - text to speech (Cazmo's words -> voice).

## The simplest way to understand the flow

```text
Microphone
  -> listener.py records audio
  -> stt.py turns it into text
  -> listener.py sends the text to the router or AI
  -> tts.py turns Cazmo's reply into audio
  -> speaker plays the reply
```

## 1. `listener.py` - the boss

Most voice changes belong in this file.

### What it controls

- Opens the microphone.
- Measures the room noise.
- Waits until you start speaking.
- Stops recording after a pause.
- Sends the recording to Whisper.
- Checks for wake words like "Cazmo".
- Sends common phrases through the fast local router.
- Sends harder questions to the AI.
- Sends replies to Piper for spoken output.

### Important settings

These values are near the top of `listener.py`:

```python
SAMPLE_RATE = 16000
BLOCK = 480
DEFAULT_THRESHOLD = 0.008
NOISE_FACTOR = 2.5
MIN_UTTERANCE_S = 0.35
```

Simple meaning:

- `SAMPLE_RATE`: microphone speed. Leave it at `16000` for Whisper.
- `BLOCK`: size of each small microphone reading.
- `DEFAULT_THRESHOLD`: how loud speech must be.
- `NOISE_FACTOR`: how much louder than room noise speech must be.
- `MIN_UTTERANCE_S`: ignore recordings shorter than this.

If Cazmo starts recording during quiet moments:

- Increase `DEFAULT_THRESHOLD`.
- Or increase `NOISE_FACTOR`.

If Cazmo misses quiet speech:

- Decrease `DEFAULT_THRESHOLD`.
- Or decrease `NOISE_FACTOR`.

Two more important settings are in `VoiceListener`:

```python
silence_s=0.7
max_s=12.0
```

- `silence_s`: stop after this many seconds of silence.
- `max_s`: never record more than this many seconds.

### Wake word setting

The current wake check is simple text matching:

```python
_WAKE_RE = re.compile(r"^(?:(?:hey|ok|okay)\s+)?cazmo\b\s*", re.IGNORECASE)
```

It understands names such as:

- "Cazmo"
- "Hey Cazmo"
- "Ok Cazmo"
- "Okay Cazmo"

To require the wake word in command-line use:

```bash
python -m voice.listener --require-wake
```

### Microphone setting

PipeWire is tried first. ALSA is used as a backup.

Set a specific PipeWire input target:

```bash
export CAZMO_MIC_TARGET="your-device-name"
```

You can find available targets with:

```bash
wpctl status
```

## 2. `stt.py` - speech to text

This file turns recorded sound into a sentence.

It uses Whisper:

```python
DEFAULT_MODEL = "openai/whisper-base.en"
SAMPLE_RATE = 16000
```

Useful environment settings:

```bash
export CAZMO_WHISPER_MODEL="openai/whisper-small.en"
export CAZMO_WHISPER_DEVICE="cpu"
export CAZMO_WHISPER_LANGUAGE="en"
```

- `CAZMO_WHISPER_MODEL`: changes Whisper's quality/size.
- `CAZMO_WHISPER_DEVICE`: use `cpu` or `cuda`.
- `CAZMO_WHISPER_LANGUAGE`: forces one language; remove it for language auto-detection.

Common simple changes:

- Faster: use `openai/whisper-tiny.en`.
- Better accuracy: use `openai/whisper-small.en`.
- Other language: use a multilingual model, such as `openai/whisper-base`, and set the language if needed.

The first run downloads and caches the Whisper model. Later runs are faster.

You can test one audio file without using the microphone:

```bash
python -m voice.listener --wav path/to/audio.wav
```

## 3. `tts.py` - text to speech

This file sends Cazmo's reply to Piper, then plays the resulting WAV audio.

The default voice is:

```python
DEFAULT_VOICE = "en_US-lessac-medium"
```

Useful environment settings:

```bash
export CAZMO_PIPER_VOICE="en_US-lessac-medium"
export CAZMO_PIPER_MODEL="/full/path/to/voice.onnx"
export CAZMO_PIPER_LENGTH_SCALE="1.0"
```

- `CAZMO_PIPER_VOICE`: selects a voice model by name.
- `CAZMO_PIPER_MODEL`: uses a specific model file.
- `CAZMO_PIPER_LENGTH_SCALE`: controls speaking speed. Larger values make Piper speak slower.

To disable voice playback while keeping text replies:

```bash
python -m voice.listener --no-tts
```

## Common change examples

### Make Cazmo stop sooner after you finish

Change this CLI value:

```bash
python -m voice.listener --silence 0.4
```

Or change the default passed by `main()` in `listener.py`.

### Make Cazmo require "Cazmo"

```bash
python -m voice.listener --require-wake
```

If you want it on in normal app startup, change `require_wake=True` in `main.py` where `run_voice_loop` is started.

### Add a new fast voice phrase

First read `core/router.py`.

Add the phrase to `PHRASES`, and add a matching response in `core/personality.py`.

Do not put every AI question in `listener.py`; add simple instant replies to the router instead.

### Make Cazmo use a more accurate Whisper model

Run:

```bash
export CAZMO_WHISPER_MODEL="openai/whisper-small.en"
python -m voice.listener
```

Small or medium models need more memory and may run slower.

## Good files to change

| Goal | File |
| --- | --- |
| Microphone behavior | `voice/listener.py` |
| Recording length or silence | `voice/listener.py` |
| Wake phrase text | `voice/listener.py` |
| Whisper model or language | `voice/stt.py` |
| Piper voice or speed | `voice/tts.py` |
| Local spoken answers | `core/router.py` and `core/personality.py` |

## Files you should usually leave alone

- `voice/__init__.py`: marks the folder as a Python package.
- `voice/__pycache__/`: generated cached Python files. Do not edit it.

## Quick test commands

Test routing and microphone helpers:

```bash
.venv/bin/python -m pytest tests/test_listener.py
```

Test the entire voice loop with text printed instead of spoken:

```bash
.venv/bin/python -m voice.listener --no-tts --no-agent
```

Test a WAV file:

```bash
.venv/bin/python -m voice.listener --wav recording.wav
```
