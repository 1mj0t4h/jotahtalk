"""Speech-to-text backends. Each takes int16 mono samples and returns text."""

from __future__ import annotations

import io
import json
import wave
from typing import Protocol

import numpy as np


class Transcriber(Protocol):
    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str: ...


def to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


class VoskTranscriber:
    """Offline, light enough for small single-board computers."""

    def __init__(self, model_path: str):
        from vosk import Model, SetLogLevel

        SetLogLevel(-1)
        self._model = Model(model_path)

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        from vosk import KaldiRecognizer

        rec = KaldiRecognizer(self._model, sample_rate)
        rec.AcceptWaveform(samples.astype(np.int16).tobytes())
        return json.loads(rec.FinalResult()).get("text", "").strip()


class FasterWhisperTranscriber:
    """Offline Whisper; better accuracy, needs more CPU and RAM."""

    def __init__(self, model: str, language: str):
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model, device="cpu", compute_type="int8")
        self._language = language

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        audio = samples.astype(np.float32) / 32768.0
        if sample_rate != 16000:
            idx = np.linspace(0, len(audio) - 1, int(len(audio) * 16000 / sample_rate))
            audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
        segments, _ = self._model.transcribe(audio, language=self._language, beam_size=1)
        return " ".join(s.text.strip() for s in segments).strip()


class OpenAITranscriber:
    """Cloud transcription through the OpenAI audio API (needs OPENAI_API_KEY)."""

    def __init__(self, model: str, language: str):
        from openai import OpenAI

        self._client = OpenAI()
        self._model = model
        self._language = language

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> str:
        wav = to_wav_bytes(samples, sample_rate)
        result = self._client.audio.transcriptions.create(
            model=self._model, file=("speech.wav", wav, "audio/wav"), language=self._language
        )
        return result.text.strip()


def make_transcriber(cfg: dict) -> Transcriber:
    s = cfg["stt"]
    lang = cfg["persona"]["language"]
    kind = s["backend"]
    if kind == "vosk":
        return VoskTranscriber(s["model_path"])
    if kind == "faster_whisper":
        return FasterWhisperTranscriber(s["whisper_model"], lang)
    if kind == "openai":
        return OpenAITranscriber(s["openai_model"], lang)
    raise ValueError(f"Unknown stt.backend: {kind}")
