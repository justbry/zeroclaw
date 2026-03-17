# Voice Channel (local offline)

> **Status:** experimental - requires `--features channel-voice-whisper` build.
> Wake word daemon mode requires `--features channel-voice-wakeword`.

The voice channel lets you talk to ZeroClaw through your microphone and hear responses through your
speakers - with no cloud API dependency. Everything runs locally:

- **Microphone capture** via `cpal` (cross-platform)
- **VAD gating** via `webrtc-vad` (20 ms frames, silence detection)
- **WAV writing** via `hound`
- **STT** via `whisper-rs` in-process (ggml-base.en.bin auto-downloaded on first start)
- **TTS** via macOS `say` subprocess (`use_system_tts = true`)

---

## Prerequisites

1. **Build with `channel-voice-whisper` feature:**

   ```bash
   cargo build --features channel-voice-whisper
   ```

   The whisper model (`ggml-base.en.bin`, ~142 MB) is downloaded automatically to
   `~/.zeroclaw/models/whisper/` on first start if not already present.

2. **macOS** for TTS via `say`. Set `use_system_tts = true` in config.

---

## Terminal Voice Mode (`zeroclaw agent --voice`)

The simplest way to use voice - no wake word, no daemon.
Speak immediately after the prompt; silence for `vad_silence_ms` ms ends your turn.

```bash
zeroclaw agent --voice
```

Requires `[channels_config.voice]` in your config file (see below).

**Flow:**

```
Listening... (Ctrl+C to exit)
  [you speak]
  -> VAD gates frames -> WAV written to tmpfile
  -> whisper-rs transcribes in-process
  -> transcript sent to agent
  -> agent responds
  -> say "response text" -v Samantha
repeat
```

---

## Daemon Mode (always-on, wake word)

Requires `--features channel-voice-wakeword`. Set `wake_model_path` to an OpenWakeWord model
directory containing `melspectrogram.onnx`, `embedding_model.onnx`, and a classifier `.onnx`.

```
Listening for "hey claw"...
  [OWW detects wake word]
Wake word detected, listening...
  [VAD capture -> whisper STT -> agent -> say TTS]
```

Config:

```toml
[channels_config.voice]
use_system_tts  = true
wake_word       = "hey claw"
wake_model_path = "~/.zeroclaw/models/oww/hey_claw"
voice           = "Samantha"
vad_silence_ms  = 800
```

---

## Configuration Reference

All fields live under `[channels_config.voice]`.

| Key | Default | Description |
|---|---|---|
| `use_system_tts` | `false` | Use macOS `say` for TTS. macOS only. |
| `whisper_model_path` | (auto) | Path to a GGML model file. If omitted, `ggml-base.en.bin` is downloaded to `~/.zeroclaw/models/whisper/` on first start. |
| `wake_word` | `"hey claw"` | Wake phrase for daemon mode. |
| `wake_model_path` | `null` | Path to an OWW model directory. Omit for terminal mode (no wake word). |
| `voice` | `"af"` | Voice name passed to `say -v`. See `say -v ?` for options. |
| `vad_silence_ms` | `800` | Milliseconds of silence that ends an utterance. |
| `say_voice` | `null` | Override `voice` for `say` specifically. |

### Minimal config for `--voice` terminal mode

```toml
[channels_config.voice]
use_system_tts = true
```

### Full config example

```toml
[channels_config.voice]
use_system_tts     = true
voice              = "Samantha"
vad_silence_ms     = 800
# whisper_model_path = "~/.zeroclaw/models/whisper/ggml-base.en.bin"  # optional override
```

---

## Available `say` Voices (macOS)

```bash
say -v ?
```

Common voices: `Samantha` (en-US default), `Alex`, `Fred`, `Victoria`, `Karen` (en-AU),
`Daniel` (en-GB).

---

## Build Features

The voice channel is opt-in to keep the default binary small.

```bash
# STT (whisper in-process) + TTS (say) - recommended
cargo build --features channel-voice-whisper

# Add wake word daemon mode (OpenWakeWord via tract-onnx)
cargo build --features channel-voice-whisper,channel-voice-wakeword

# Clippy
cargo clippy --features channel-voice-whisper --all-targets -- -D warnings

# Tests
cargo test --features channel-voice-whisper
```

| Feature | Deps added | What it enables |
|---|---|---|
| `channel-voice` | `cpal`, `webrtc-vad`, `hound` | mic capture + VAD base |
| `channel-voice-whisper` | `whisper-rs` | in-process STT (implies channel-voice) |
| `channel-voice-wakeword` | `tract-onnx` + OWW models | OWW wake word daemon (implies channel-voice) |

---

## How It Works

### Microphone Capture

`VoiceChannel::record_and_transcribe()` runs in a `tokio::task::spawn_blocking` thread:

1. Opens default input device at 16 kHz mono via `cpal`.
2. Buffers 20 ms frames and feeds them to `webrtc-vad`.
3. Collects frames while speech is active; stops after `vad_silence_ms` of silence.
4. Writes collected frames to a `tempfile::NamedTempFile` as 16-bit PCM WAV via `hound`.

### STT

`whisper-rs` runs the GGML model in-process. Audio is converted from i16 PCM to f32,
then passed through `WhisperState::full()`. No subprocess, no cold-start latency.

### TTS

Response text passes through `clean_markdown()` (strips YAML frontmatter, code blocks,
headings, bold/italic, list markers, blockquotes, horizontal rules). The cleaned text is
then spoken via `say -v <voice>`.

### Whisper Model Auto-Download

On first start, if `whisper_model_path` is not set (or the configured path does not exist),
`ggml-base.en.bin` (~142 MB) is downloaded from HuggingFace to
`~/.zeroclaw/models/whisper/`. Download progress is logged every 10 MB. An interrupted
download leaves only a temp file; the full download retries on next start.

---

## Known Limitations

| Issue | Impact | Workaround / Plan |
|---|---|---|
| Wake word requires `channel-voice-wakeword` feature | Daemon mode errors on `wake_model_path` without it | Build with `--features channel-voice-wakeword` |
| TTS macOS-only | No TTS on Linux/Windows | Set `use_system_tts = false` to suppress the warning; TTS is skipped |
| No streaming TTS | Full response is spoken after generation completes | Future work |
| Single microphone | No multi-device selection | cpal default input; override not yet exposed in config |

---

## Rollback

To remove the voice channel from a build:

```bash
cargo build  # default features, no channel-voice
```

Config key `[channels_config.voice]` is silently ignored when the feature is not compiled in
(serde unknown-field handling).

To remove the feature entirely, revert:
- `Cargo.toml` (remove `channel-voice*` features + `cpal`/`webrtc-vad`/`hound`/`whisper-rs` deps)
- `src/channels/voice.rs` (delete file)
- `src/channels/mod.rs` (remove `pub mod voice` and `pub use voice::VoiceChannel`)
- `src/config/schema.rs` (remove `VoiceConfig` struct and `voice` field on `ChannelsConfig`)
- `src/main.rs` (remove `--voice` arg)
- `src/agent/loop_.rs` (remove voice branch and `voice_mode` param)
