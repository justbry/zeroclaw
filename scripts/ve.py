#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "cappa>=0.31.0",
#   "faster-whisper>=1.2.1",
#   "sounddevice>=0.5.5",
#   "kokoro-onnx>=0.5.0",
# ]
# ///
"""ve — echo with voice, simple cross-platform voice CLI for TTS and STT."""

from __future__ import annotations

import os
import sys
import tempfile
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Optional, Union

import cappa
import numpy as np

__version__ = "0.2.0"

# Audio constants
KOKORO_SAMPLE_RATE = 24000  # Hz, Kokoro TTS output
WHISPER_SAMPLE_RATE = 16000  # Hz, Whisper STT input
PCM_INT16_MAX = 32767  # Maximum value for 16-bit PCM
WAV_SAMPLE_WIDTH = 2   # bytes (int16)
WAV_CHANNELS = 1       # mono audio


def clean_markdown(text: str) -> str:
    """Remove markdown syntax for speech-friendly plain text."""
    import re

    # Remove YAML frontmatter
    text = re.sub(r'^---\n.*?\n---\n', '', text, flags=re.DOTALL | re.MULTILINE)
    # Remove code blocks
    text = re.sub(r'```[\s\S]*?```', '', text)
    # Remove inline code
    text = re.sub(r'`([^`]+)`', r'\1', text)
    # Convert links to text
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    # Remove images
    text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', '', text)
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    # Remove headings
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # Remove bold/italic
    text = re.sub(r'\*\*([^\*]+)\*\*', r'\1', text)
    text = re.sub(r'__([^_]+)__', r'\1', text)
    text = re.sub(r'\*([^\*]+)\*', r'\1', text)
    text = re.sub(r'_([^_]+)_', r'\1', text)
    # Remove list markers
    text = re.sub(r'^[\s]*[-\*\+]\s+', '', text, flags=re.MULTILINE)
    # Remove blockquotes
    text = re.sub(r'^>\s+', '', text, flags=re.MULTILINE)
    # Remove horizontal rules
    text = re.sub(r'^[\-\*_]{3,}$', '', text, flags=re.MULTILINE)
    # Clean up whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'  +', ' ', text)

    return text.strip()


def list_voices() -> list[dict]:
    """List available Kokoro voices."""
    return [
        {"id": "af", "description": "American female (default)"},
        {"id": "af_bella", "description": "American female"},
        {"id": "af_nicole", "description": "American female"},
        {"id": "af_sarah", "description": "American female"},
        {"id": "af_sky", "description": "American female"},
        {"id": "am_adam", "description": "American male"},
        {"id": "am_michael", "description": "American male"},
        {"id": "bf_emma", "description": "British female"},
        {"id": "bf_isabella", "description": "British female"},
        {"id": "bm_george", "description": "British male"},
        {"id": "bm_lewis", "description": "British male"},
    ]


def write_wav_file(
    output_path: Path,
    audio_samples: np.ndarray,
    sample_rate: int,
    dtype: str = "float32"
) -> None:
    """Write audio samples to WAV file (converts float32 to int16 PCM if needed)."""
    audio_int16 = (audio_samples * PCM_INT16_MAX).astype(np.int16) if dtype == "float32" else audio_samples.astype(np.int16)

    with wave.open(str(output_path), 'wb') as wf:
        wf.setnchannels(WAV_CHANNELS)
        wf.setsampwidth(WAV_SAMPLE_WIDTH)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())


def validate_voice(voice: str) -> None:
    """Validate voice parameter before model load."""
    if voice not in {v["id"] for v in list_voices()}:
        available = ", ".join(sorted(v["id"] for v in list_voices()))
        error_exit(
            f"Invalid voice: {voice}",
            hint=f"Available voices: {available}\nRun 'uv run ve.py voices' for details"
        )


def download_with_progress(url: str, dest_path: Path, description: str = "Downloading") -> None:
    """Download file with progress bar using urllib reporthook."""
    import time
    start_time = time.time()

    def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            mb_downloaded = (block_num * block_size) / (1024 * 1024)
            print(f"\r{description}... {mb_downloaded:.1f}MB", end="", file=sys.stderr)
            return

        downloaded = block_num * block_size
        percent = min(100.0, (downloaded / total_size) * 100)
        mb_downloaded = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)

        elapsed = time.time() - start_time
        speed_str = f" - {mb_downloaded / elapsed:.1f}MB/s" if elapsed > 0 and block_num > 0 else ""

        print(
            f"\r{description}... {percent:.1f}% ({mb_downloaded:.1f}MB / {mb_total:.1f}MB){speed_str}",
            end="",
            file=sys.stderr
        )

    try:
        urllib.request.urlretrieve(url, dest_path, reporthook=_reporthook)
        print(file=sys.stderr)
    except Exception as e:
        print(file=sys.stderr)
        error_exit(f"Download failed: {e}", hint="Check internet connection")


def error_exit(message: str, hint: Optional[str] = None) -> None:
    """Print error message and exit with code 1."""
    print(f"Error: {message}", file=sys.stderr)
    if hint:
        print(f"Hint: {hint}", file=sys.stderr)
    sys.exit(1)


def _get_speak_text(text: Optional[str]) -> str:
    """Get text from argument or stdin."""
    if text is None:
        if sys.stdin.isatty():
            error_exit(
                "No text provided",
                hint='Pipe text with echo "text" | ve speak or provide as argument: ve speak "text"'
            )
        text = sys.stdin.read().strip()

    if not text:
        error_exit("Empty text provided")

    return text


class KokoroTTS:
    """Minimal Kokoro TTS wrapper for cross-platform speech synthesis."""

    def __init__(self):
        try:
            from kokoro_onnx import Kokoro
        except ImportError:
            raise ImportError("Kokoro not installed. Run: uv pip install kokoro-onnx")

        cache_dir = Path.home() / ".cache" / "kokoro-onnx"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / "kokoro-v0_19.onnx"
        voices_path = cache_dir / "voices.bin"

        if not model_path.exists():
            download_with_progress(
                "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx",
                model_path,
                "⬇️  Downloading Kokoro model (~400MB)"
            )

        if not voices_path.exists():
            download_with_progress(
                "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.bin",
                voices_path,
                "⬇️  Downloading Kokoro voices"
            )

        print("✓ Kokoro loaded", file=sys.stderr)
        self.model = Kokoro(str(model_path), str(voices_path))
        self.sample_rate = KOKORO_SAMPLE_RATE

    def speak(self, text: str, voice: str = "af", speed: float = 1.0):
        """Synthesize speech and return (samples, sample_rate)."""
        samples, sr = self.model.create(text, voice=voice, speed=speed, lang="en-us")
        return np.array(samples, dtype=np.float32), sr


_kokoro_model = None

def get_kokoro_model() -> KokoroTTS:
    """Get or create singleton Kokoro model."""
    global _kokoro_model
    if _kokoro_model is None:
        _kokoro_model = KokoroTTS()
    return _kokoro_model


def record_mic(duration: float = 5.0, sample_rate: int = WHISPER_SAMPLE_RATE) -> Path:
    """Record from microphone for fixed duration."""
    import sounddevice as sd

    fd, temp_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    out = Path(temp_path)

    print(f"⏺ Recording {duration}s (press Ctrl+C to stop early)...", file=sys.stderr)

    try:
        audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
    except KeyboardInterrupt:
        print("\n✓ Recording stopped early", file=sys.stderr)
        sd.stop()
        audio = np.zeros(0, dtype="float32")

    write_wav_file(out, audio, sample_rate, dtype="float32")

    secs = len(audio) / sample_rate
    print(f"✓ {secs:.1f}s recorded", file=sys.stderr)
    return out


class STTModel:
    """faster-whisper STT model wrapper."""

    def __init__(self, model_size: str = "base"):
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise ImportError("faster-whisper not installed. Run: uv pip install faster-whisper")

        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, audio_path: Path):
        """Transcribe audio file to text."""
        segments, _ = self.model.transcribe(str(audio_path), vad_filter=True)
        for segment in segments:
            yield segment.text.strip()


_stt_models = {}

def get_stt_model(model_size: str = "base") -> STTModel:
    """Get or create singleton STT model for given size."""
    global _stt_models
    if model_size not in _stt_models:
        _stt_models[model_size] = STTModel(model_size)
    return _stt_models[model_size]


@dataclass
class Speak:
    """Speak text using Kokoro TTS. Auto-detects and cleans .md files."""

    text: Optional[str] = None
    output: Annotated[Optional[Path], cappa.Arg(short="-o", long="--output")] = None
    voice: Annotated[str, cappa.Arg(short="-v", long="--voice")] = "af"
    speed: Annotated[float, cappa.Arg(short="-s", long="--speed")] = 1.0
    md: Annotated[bool, cappa.Arg(long="--md")] = False

    def __call__(self) -> None:
        # Check if text is a path to a markdown file
        is_md_file = False
        if self.text:
            potential_path = Path(self.text)
            if potential_path.exists() and potential_path.suffix.lower() in {'.md', '.mdx', '.markdown'}:
                is_md_file = True
                text = potential_path.read_text()
            else:
                text = self.text
        else:
            # Read from stdin
            text = _get_speak_text(self.text)

        # Clean markdown if it's a .md file or --md flag is set
        if is_md_file or self.md:
            text = clean_markdown(text)

        if not text:
            error_exit("No text after processing")

        validate_voice(self.voice)

        try:
            kokoro = get_kokoro_model()
            samples, sample_rate = kokoro.speak(text, voice=self.voice, speed=self.speed)

            if self.output:
                write_wav_file(self.output, samples, sample_rate, dtype="float32")
                print(f"✓ Saved to {self.output}", file=sys.stderr)
            else:
                import sounddevice as sd
                sd.play(samples, sample_rate)
                sd.wait()
                print(f"✓ Spoken with {self.voice}", file=sys.stderr)

        except ImportError as e:
            error_exit(str(e), hint="Run: uv pip install kokoro-onnx sounddevice")
        except Exception as e:
            error_exit(
                f"Failed to synthesize speech: {e}",
                hint="Try --voice af or use 'uv run ve.py voices' to list available voices"
            )


@dataclass
class Listen:
    """Transcribe audio using STT. Records from mic if --mic flag used."""

    audio: Annotated[Optional[Path], cappa.Arg(long="--audio")] = None
    mic: bool = False
    duration: Annotated[float, cappa.Arg(short="-d", long="--duration")] = 5.0
    model: Annotated[str, cappa.Arg(short="-m", long="--model")] = "base"

    def __call__(self) -> None:
        if self.mic and self.audio is not None:
            error_exit(
                "Cannot use both --mic and --audio",
                hint="Choose one: --mic to record or --audio <file> to transcribe a file"
            )

        if not self.mic and self.audio is None:
            error_exit(
                "No audio source provided",
                hint="Use --mic to record or --audio <file> to transcribe a file"
            )

        audio_path = record_mic(duration=self.duration) if self.mic else self.audio

        if not self.mic and not audio_path.exists():
            error_exit(f"File not found: {audio_path}")

        try:
            stt = get_stt_model(model_size=self.model)
            for text in stt.transcribe(audio_path):
                print(text)
        except Exception as e:
            error_exit(
                f"Failed to transcribe audio: {e}",
                hint="Try --model base or use 'uv run ve.py devices' to check audio devices"
            )


@dataclass
class Voices:
    """List available Kokoro TTS voices."""

    def __call__(self) -> None:
        print("Available Kokoro Voices:\n")
        for v in list_voices():
            desc = v['description'] + " (default)" if v['id'] == "af" and "(default)" not in v['description'] else v['description']
            print(f"  {v['id']:15} {desc}")
        print(f"\nUsage: ve speak \"text\" -v <voice_id>")
        print(f"Example: ve speak \"Hello\" -v am_adam")


@dataclass
class Devices:
    """List audio input/output devices."""

    def __call__(self) -> None:
        try:
            import sounddevice as sd
            print("Audio devices:\n")
            print(sd.query_devices())
        except ImportError:
            error_exit("sounddevice not installed", hint="Run: uv pip install sounddevice")


@dataclass
class CLI:
    """Local-first voice CLI — speak & transcribe with AI."""

    subcommand: cappa.Subcommands[Union[Speak, Listen, Voices, Devices]]
    version: Annotated[bool, cappa.Arg(short="-V", long="--version")] = False


def main() -> None:
    """Main entry point."""
    if "--version" in sys.argv or "-V" in sys.argv:
        print(f"ve version {__version__}")
        return

    result = cappa.parse(CLI)
    result.subcommand()


if __name__ == "__main__":
    main()
