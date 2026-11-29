"""Text-to-speech backends. Each returns (int16 mono samples, sample_rate)."""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Protocol

import numpy as np


class Synthesizer(Protocol):
    def synthesize(self, text: str) -> tuple[np.ndarray, int]: ...


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as w:
        rate = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"Only 16-bit WAV is supported, got {width * 8}-bit")
    samples = np.frombuffer(raw, dtype=np.int16)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return samples, rate


_WINDOWS_ESPEAK = (
    r"C:\Program Files\eSpeak NG\espeak-ng.exe",
    r"C:\Program Files (x86)\eSpeak NG\espeak-ng.exe",
)


class EspeakSynthesizer:
    """Synthetic-sounding but tiny and fully offline (espeak-ng)."""

    def __init__(self, voice: str, speed: int, pitch: int):
        self._bin = (
            shutil.which("espeak-ng")
            or shutil.which("espeak")
            or next((p for p in _WINDOWS_ESPEAK if Path(p).exists()), None)
        )
        if not self._bin:
            raise RuntimeError("espeak-ng is not installed (apt install espeak-ng)")
        self.voice, self.speed, self.pitch = voice, speed, pitch

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        out = subprocess.run(
            [self._bin, "-v", self.voice, "-s", str(self.speed), "-p", str(self.pitch), "--stdout", text],
            capture_output=True,
            check=True,
        )
        return read_wav(out.stdout)


class SystemSynthesizer:
    """The operating system's own voices (SAPI on Windows, NSSpeech on macOS, espeak on Linux)."""

    def __init__(self, voice: str | None, speed: int):
        import pyttsx3

        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", speed)
        if voice:
            wanted = voice.lower()
            for v in self._engine.getProperty("voices"):
                langs = " ".join(str(x) for x in (getattr(v, "languages", None) or []))
                if wanted in f"{v.id} {v.name} {langs}".lower():
                    self._engine.setProperty("voice", v.id)
                    break

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.wav"
            self._engine.save_to_file(text, str(path))
            self._engine.runAndWait()
            return read_wav(path.read_bytes())


class PiperSynthesizer:
    """Natural-sounding offline neural voices (https://github.com/rhasspy/piper)."""

    def __init__(self, model: str):
        self._bin = shutil.which("piper")
        if not self._bin:
            raise RuntimeError("piper is not installed (pip install piper-tts)")
        self.model = model

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.wav"
            subprocess.run(
                [self._bin, "--model", self.model, "--output_file", str(path)],
                input=text.encode("utf-8"),
                capture_output=True,
                check=True,
            )
            return read_wav(path.read_bytes())


class OpenAISynthesizer:
    """Cloud voices through the OpenAI audio API (needs OPENAI_API_KEY)."""

    def __init__(self, model: str, voice: str):
        from openai import OpenAI

        self._client = OpenAI()
        self.model, self.voice = model, voice

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        resp = self._client.audio.speech.create(
            model=self.model, voice=self.voice, input=text, response_format="wav"
        )
        return read_wav(resp.content)


def make_synthesizer(cfg: dict) -> Synthesizer:
    t = cfg["tts"]
    kind = t["backend"]
    if kind == "espeak":
        return EspeakSynthesizer(t["voice"], t["speed"], t["pitch"])
    if kind == "system":
        return SystemSynthesizer(t["voice"], t["speed"])
    if kind == "piper":
        return PiperSynthesizer(t["piper_model"])
    if kind == "openai":
        return OpenAISynthesizer(t["openai_model"], t["openai_voice"])
    raise ValueError(f"Unknown tts.backend: {kind}")
