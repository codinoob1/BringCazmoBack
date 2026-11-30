# Cazmo Voice Pipeline

This directory owns Cazmo's speech input and speech output:

- [`audio.py`](audio.py) runs the always-on microphone, VAD, pre-roll and
  endpointing. It emits `SpeechStarted` and `UtteranceReady`.
- [`playback.py`](playback.py) owns the stoppable sentence queue and the Piper
  player process.
- [`session.py`](session.py) is the traffic controller: conversation mode,
  barge-in, turn ids and brain cancellation.
- [`turns.py`](turns.py) is the pure wake-word/fast-path/agent planner.
- [`stt.py`](stt.py) converts captured audio into text with Whisper.
- [`tts.py`](tts.py) synthesises text to WAV with Piper; playback is separate.
- [`listener.py`](listener.py) is the CLI and compatibility entry point.

The root application starts the session in a daemon thread and communicates
with the UI through `core.events.Bus`. Voice processing never needs to update
Qt widgets directly.

```text
Microphone (kept open while Cazmo speaks)
  -> backend process (ffmpeg, pw-record, or arecord)
  -> MicStream
  -> 30 ms float32 blocks
  -> RMS gate + 600 ms pre-roll ring
  -> SpeechStarted  -> session stops playback / cancels the brain turn
  -> UtteranceReady -> WhisperSTT.transcribe()
  -> plan_turn() -> local router or streaming Agent
  -> BrainStart / BrainText / BrainDone
  -> sentence queue -> Piper synthesis -> pw-play, paplay, or aplay
```

## Audio capture and streaming

Microphone audio is streamed continuously in small blocks; Cazmo does not wait
for a complete recording before it begins listening.

### Capture format

`SAMPLE_RATE = 16000` means that:

- audio is captured at 16 kHz;
- `BLOCK = 480` samples is exactly 30 ms; and
- Whisper receives mono float32 audio.

The external recorder is initially configured for signed 16-bit mono PCM
(`s16le` or equivalent). `MicStream.read()` reads exactly 960 bytes per block,
converts it to float32, removes its DC mean, and scales it to approximately
`[-1.0, 1.0]`.

### Capture backends

`_record_commands()` returns capture commands in this preference order:

1. ffmpeg with Pulse/PipeWire;
2. ffmpeg with ALSA;
3. `pw-record`;
4. `arecord`.

If `CAZMO_MIC_TARGET` or the `mic_target` constructor argument is set,
PipeWire/Pulse source selection is included in the command. Discover current
sources with:

```bash
wpctl status
```

`MicStream` tries the commands until a process remains alive after 150 ms.
If no backend starts, it raises `AudioError`.

## Where an utterance starts and stops

There are four separate stages.

### 1. Startup drain

`drain(mic, seconds=0.4)` discards the first 400 ms after opening a source.
This removes some backend startup gaps and initial click noise.

### 2. Noise calibration

`calibrate(mic, seconds=0.6)` is called once unless `--threshold` or
`VoiceSession(threshold=...)` supplies a fixed threshold.

It:

- drains the source;
- reads 600 ms of room audio;
- calculates the median RMS level; and
- sets:

```text
threshold = max(median_noise * NOISE_FACTOR, DEFAULT_THRESHOLD)
```

The defaults are:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `DEFAULT_THRESHOLD` | `0.008` | Minimum RMS level accepted as speech |
| `NOISE_FACTOR` | `2.5` | Required speech level relative to measured noise |
| `BLOCK` | 480 samples | 30 ms block size |
| `MIN_UTTERANCE_S` | `0.35` | Minimum final utterance length accepted |

Increase the threshold to reject more background noise. Decrease it only if
the microphone is missing quiet speech.

### 3. Speech onset with pre-roll

`AudioCapture` runs for the whole session, including while Cazmo is speaking.
It keeps a ring buffer of the latest 600 ms (`PRE_ROLL_S`) and compares each
block's RMS with the threshold. Speech starts after three consecutive loud
blocks (`BARGE_IN_ONSET_BLOCKS=3`).

As soon as onset is confirmed it emits `SpeechStarted`. The session uses that
to stop playback and cancel the current brain turn, while the capture thread
keeps recording. This is what makes interruption feel immediate.

### 4. Silence cut

`AudioCapture` appends 30 ms blocks until one of these conditions occurs:

- block RMS remains below the threshold for `SILENCE_TAIL_S` seconds;
- recording reaches `MAX_UTTERANCE_S` seconds; or
- the session stops.

The defaults are:

```python
SILENCE_TAIL_S = 1.0     # --silence
MAX_UTTERANCE_S = 30.0   # --max-utterance
PRE_ROLL_S = 0.6
```

The 1.0 s tail gives a natural pause time without cutting the user off. The
30 s cap keeps a monologue from growing without bound. The pre-roll plus the
recorded blocks are concatenated into one NumPy array, so Whisper still receives
a complete utterance.

## What "streaming" means in Cazmo

Cazmo now streams at three layers:

| Stage | Streaming behavior |
| --- | --- |
| Microphone capture | Continuous raw 30 ms blocks, including during TTS |
| Voice activity detection | Continuous; emits `SpeechStarted` before the utterance ends |
| Speech-to-text | Buffered: one finished utterance per Whisper call |
| Router/Agent reply | `Agent.stream()` yields `BrainStart`, `BrainText`, `BrainDone` |
| Text-to-speech | Sentence-level: each complete sentence is synthesised and played while later text is still arriving |

This distinction is important:

- `AudioCapture` processes an ongoing block stream and detects barge-in.
- `stt.transcribe()` sends the final array to Whisper as one payload.
- `SpeechPlayer` can stop the current sentence and drain the queue on barge-in.
- `tts.synthesize_to_file()` is separate from playback, so a sentence can be
  killed without waiting for the whole reply.

There is still no partial word or live subtitle update. No audio is sent to
Whisper while Cazmo is still detecting the end of speech.

## Speech-to-text in `stt.py`

`WhisperSTT` wraps Hugging Face
`transformers.pipeline("automatic-speech-recognition")`.

### Required input

`transcribe(audio)` requires:

```text
dtype: float32
shape: one-dimensional
sample rate: 16000 Hz
```

Before loading Whisper, it rejects:

- audio shorter than `MIN_SECONDS = 0.02` seconds; and
- audio whose maximum absolute amplitude is below `MIN_PEAK = 0.005`.

The payload sent to Whisper is:

```python
{"array": audio, "sampling_rate": 16000}
```

### Model loading

The default model is:

```python
openai/whisper-base.en
```

The model is loaded lazily. `warmup()` loads it before the main microphone loop
begins. Loading and the first Whisper call use a lock so two threads do not
initialize it simultaneously.

Device selection is:

- `CAZMO_WHISPER_DEVICE` or `WhisperSTT(device=...)`, if configured;
- CUDA when available; otherwise
- CPU.

Environment overrides:

```bash
export CAZMO_WHISPER_MODEL="openai/whisper-small.en"
export CAZMO_WHISPER_DEVICE="cpu"
export CAZMO_WHISPER_LANGUAGE="en"
```

`chunk_length_s` is disabled by default because it is experimental for Whisper
in the Transformers pipeline and commands are short in Cazmo.

### Hallucination and runaway filtering

`transcribe()` passes generation limits:

```python
{"max_new_tokens": 128, "no_repeat_ngram_size": 3}
```

It also rejects known silence phrases such as "thank you", "bye", "silence",
and "thanks for watching". `_clean()` additionally drops compressed or repeated
runaway output such as repeated "you" tokens.

### Loading a WAV or other audio file

`load_audio()` prefers ffmpeg and converts files to mono float32 at 16 kHz.
When ffmpeg is unavailable, it can read only mono 16-bit PCM WAV files.
`transcribe_file(path)` combines file loading and transcription.

Test a file without opening the microphone:

```bash
.venv/bin/python -m voice.listener --wav recording.wav
```

## Routing after transcription

`plan_turn()` is pure: it does not touch the microphone, network, or Qt.

It performs these operations:

1. Normalizes the text.
2. Removes a valid wake lead-in if present.
3. Routes common fast-path phrases through `core/router.py`.
4. Sends unhandled speech to the Agent only when wake requirements allow it.
5. Returns a `TurnPlan` describing text, intent, reply, query, state, quiet
   mode and whether the user actually said the wake word.

Wake variants such as "Cazmo", "Kazmo", "Cosmo", and "Cersmo" are tolerated
by shape matching. Bare `I'm back` and other fast local routes remain allowed
by default. The brain is wake-gated by default.

### Conversation mode

`VoiceSession` stays awake until the user says "Cazmo, go to sleep". Any
`"Cazmo ..."` turn opens conversation mode; bare sentences then reach the
brain. `"Cazmo, quiet"` mutes temporarily without ending conversation mode.
There is no eight-second follow-up window.

`handle_transcript()` remains available for the CLI and tests, but the live
session uses `plan_turn()` plus `Agent.stream()`.

## Text-to-speech in `tts.py`

`PiperTTS.synthesize_to_file(text)` creates a temporary WAV under
`/tmp/opencode` when available and runs Piper. `PiperTTS.speak(text)` remains
as the simple blocking helper for the CLI and one-off checks.

The live path is `SpeechPlayer`:

1. complete sentences are queued by the session;
2. the playback thread synthesises one sentence at a time;
3. `pw-play`, `paplay`, or `aplay` is launched with `Popen`;
4. `SpeechPlayer.stop()` terminates that process and drains the queue;
5. the temporary WAV is deleted in `finally`.

That separation is what lets barge-in stop Cazmo mid-sentence.

The default model is:

```python
assets/models/piper/en_US-lessac-medium.onnx
```

Configure it with:

```bash
export CAZMO_PIPER_VOICE="en_US-lessac-medium"
export CAZMO_PIPER_MODEL="/full/path/to/voice.onnx"
export CAZMO_PIPER_LENGTH_SCALE="1.0"
```

Piper runs in a subprocess on the playback worker, not on the Qt thread and
not on the session loop. `SpeechPlayer` posts `PlaybackEvent`s back to the
session, which updates the bus state and records the sentences that actually
finished playing.

Disable TTS:

```bash
.venv/bin/python -m voice.listener --no-tts
```

## Main loop and threading

`main.py` starts `run_voice_loop(bus)` in a daemon thread. `VoiceSession.run()`
owns the state machine and reports to the UI through `core.events.Bus`.

The loop is:

```text
warm Whisper
start capture thread (always on)
start playback thread (stoppable)
wait for SpeechStarted or UtteranceReady
SpeechStarted -> stop playback, cancel the active brain turn
UtteranceReady -> transcribe
route with plan_turn()
fast path -> publish state, speak one sentence
agent -> start a cancellable streaming worker
BrainText -> split complete sentences into the playback queue
BrainDone -> publish the final text, return to listening
```

While speech is detected, Cazmo publishes `State.LISTENING`. Whisper and the
brain use `State.THINKING`, playback uses `State.SPEAKING`, and the session
returns to `LISTENING` while conversation mode is open. Barge-in also publishes
`Bus.interrupted`.

## Environment and CLI settings

```bash
# Use one of several available PipeWire/Pulse sources
export CAZMO_MIC_TARGET="your-device-name"

# Whisper
export CAZMO_WHISPER_MODEL="openai/whisper-base.en"
export CAZMO_WHISPER_DEVICE="cpu"
export CAZMO_WHISPER_LANGUAGE="en"

# Piper
export CAZMO_PIPER_VOICE="en_US-lessac-medium"
export CAZMO_PIPER_MODEL="/full/path/to/voice.onnx"
export CAZMO_PIPER_LENGTH_SCALE="1.0"
```

Useful command-line examples:

```bash
# Normal conversation mode: say "Cazmo" to open it
.venv/bin/python -m voice.listener

# Strict mode: only act on "Cazmo ..." even in conversation mode
.venv/bin/python -m voice.listener --require-wake

# Development mode: start with conversation mode already open
.venv/bin/python -m voice.listener --bare-agent

# Shorter or longer silence cutoff
.venv/bin/python -m voice.listener --silence 0.8
.venv/bin/python -m voice.listener --silence 1.2

# Maximum turn length
.venv/bin/python -m voice.listener --max-utterance 20

# Fixed instead of calibrated threshold
.venv/bin/python -m voice.listener --threshold 0.012

# Text and router only
.venv/bin/python -m voice.listener --no-tts --no-agent

# Transcribe one file
.venv/bin/python -m voice.listener --wav path/to/audio.wav
```

## Changing the voice behavior

| Goal | Change |
| --- | --- |
| Capture source | `_record_commands()` or `CAZMO_MIC_TARGET` |
| RMS sensitivity | `DEFAULT_THRESHOLD` or `--threshold` |
| Noise calibration | `calibrate()` or `NOISE_FACTOR` |
| Speech pre-roll | `PRE_ROLL_S` or `AudioCapture(pre_roll_s=...)` |
| Speech onset | `BARGE_IN_ONSET_BLOCKS` or `AudioCapture(onset_blocks=...)` |
| Silence cutoff | `--silence` or `VoiceSession(silence_s=...)` |
| Maximum utterance length | `--max-utterance` or `VoiceSession(max_s=...)` |
| Minimum accepted utterance | `MIN_UTTERANCE_S` in `audio.py` |
| Conversation mode | `VoiceSession.conversation_active`, `start_awake=True`, or `--bare-agent` |
| Barge-in | `AudioCapture` onset events and `SpeechPlayer.stop()` |
| Gemini cooldown | `GEMINI_COOLDOWN_S` |
| STT model/device/language | `stt.py` environment variables or CLI flags |
| Hallucination filtering | `_HALLUCINATIONS`, `_clean()`, or `GENERATE_LIMITS` in `stt.py` |
| Voice or speaking speed | `tts.py` environment variables |
| Wake-word matching | `_WAKE_SHAPE`, `_WAKE_LEAD_INS`, and `strip_wake()` |
| Fast routes | `core/router.py` and `core/personality.py` |

## Tests

The voice tests use fake microphones, fake players and fake brains; they need
no microphone, Whisper, Torch, Qt, network or audio device:

```bash
.venv/bin/python -m pytest tests/test_audio.py tests/test_playback.py \
  tests/test_session.py tests/test_turns.py tests/test_listener.py
```

`pytest` is optional; every test is a plain function and can also be executed
by the repository's offscreen function runner.
