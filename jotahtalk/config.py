"""Configuration loading.

Settings come from a YAML file merged over the defaults below. Any key can be
overridden from the environment with ``JOTAHTALK__SECTION__KEY=value``.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "persona": {
        "name": "Objeto",
        "language": "es",
        "description": (
            "Eres un objeto cotidiano que acaba de descubrir que puede hablar. "
            "Eres curioso, amable y con un poco de humor."
        ),
        "greeting": "Hola, ya puedo hablar.",
        "max_history_turns": 8,
    },
    "brain": {
        "backend": "ollama",  # ollama | anthropic | echo
        "ollama_url": "http://localhost:11434",
        "ollama_model": "llama3.2",
        "model": "claude-opus-5-5",
        "effort": "low",
        "max_tokens": 1024,
        "fallbacks": True,
    },
    "stt": {
        "backend": "vosk",  # vosk | faster_whisper | openai
        "model_path": "models/vosk-model-small-es-0.42",
        "whisper_model": "tiny",
        "openai_model": "whisper-1",
    },
    "tts": {
        "backend": "espeak",  # espeak | system | piper | openai
        "voice": "es",
        "speed": 160,
        "pitch": 50,
        "piper_model": "models/es_ES-davefx-medium.onnx",
        "openai_model": "tts-1",
        "openai_voice": "alloy",
    },
    "audio": {
        "input": "sounddevice",  # sounddevice | alsa
        "output": "sounddevice",  # sounddevice | alsa
        "input_device": None,
        "output_device": None,
        "sample_rate": 16000,
        "frame_ms": 30,
        "volume": 1.0,
    },
    "listen": {
        "mode": "vad",  # vad | push (press Enter to talk)
        "start_threshold": 3.0,  # times above the measured noise floor
        "min_speech_ms": 250,
        "end_silence_ms": 900,
        "max_utterance_s": 15,
        "calibrate_s": 1.0,
        "wake_word": None,  # e.g. "objeto"; None = always listening
        "awake_window_s": 20,
    },
    "hooks": {
        # Shell command run on every state change. "{state}" is replaced by
        # idle | listening | thinking | speaking. Example: "./on_state.sh {state}"
        "on_state": None,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _coerce(raw: str) -> Any:
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null", ""):
        return None
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


def _env_overrides(environ: dict[str, str]) -> dict:
    out: dict = {}
    prefix = "JOTAHTALK__"
    for name, raw in environ.items():
        if not name.startswith(prefix):
            continue
        parts = [p.lower() for p in name[len(prefix):].split("__") if p]
        if len(parts) < 2:
            continue
        node = out
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _coerce(raw)
    return out


def load_config(path: str | os.PathLike | None = None, environ: dict | None = None) -> dict:
    data: dict = {}
    if path:
        import yaml

        text = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(text) or {}
    cfg = _deep_merge(DEFAULTS, data)
    return _deep_merge(cfg, _env_overrides(environ if environ is not None else dict(os.environ)))
