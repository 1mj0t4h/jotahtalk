"""The "thinking" part: turns what was heard into what to say."""

from __future__ import annotations

import re
from typing import Iterable, Iterator, Protocol

VOICE_RULES = (
    "Tu respuesta se convertirá en voz. Responde con una a tres frases cortas y naturales, "
    "como en una conversación hablada. No uses markdown, listas, emojis ni símbolos que no "
    "se puedan pronunciar. Responde siempre en el idioma de la persona."
)


def build_system_prompt(persona: dict) -> str:
    return (
        f"Te llamas {persona['name']}. {persona['description'].strip()}\n\n"
        f"Idioma preferido: {persona['language']}.\n{VOICE_RULES}"
    )


_SENTENCE_END = re.compile(r"(?<=[.!?¡¿…;:])\s+|\n+")


def split_sentences(chunks: Iterable[str], min_chars: int = 12) -> Iterator[str]:
    """Group a stream of text deltas into speakable sentences as soon as they complete."""
    buf = ""
    for chunk in chunks:
        buf += chunk
        while True:
            match = None
            for m in _SENTENCE_END.finditer(buf):
                if m.start() >= min_chars:
                    match = m
                    break
            if not match:
                break
            sentence, buf = buf[: match.start()].strip(), buf[match.end():]
            if sentence:
                yield sentence
    if buf.strip():
        yield buf.strip()


class Brain(Protocol):
    def reply(self, user_text: str) -> Iterator[str]:
        """Yield the reply as text deltas while it is generated."""
        ...


class Conversation:
    def __init__(self, max_turns: int):
        self.max_turns = max_turns
        self.messages: list[dict] = []

    def add(self, role: str, text: str) -> None:
        self.messages.append({"role": role, "content": text})
        # Trim after each full exchange so the history always starts with a user turn.
        if role == "assistant" and len(self.messages) > self.max_turns * 2:
            self.messages = self.messages[-self.max_turns * 2:]


class ClaudeBrain:
    def __init__(self, cfg: dict):
        import anthropic

        b = cfg["brain"]
        self._client = anthropic.Anthropic()
        self._model = b["model"]
        self._effort = b["effort"]
        self._max_tokens = b["max_tokens"]
        self._fallbacks = b["fallbacks"]
        self._system = build_system_prompt(cfg["persona"])
        self.history = Conversation(cfg["persona"]["max_history_turns"])

    def reply(self, user_text: str) -> Iterator[str]:
        self.history.add("user", user_text)
        kwargs = dict(
            model=self._model,
            max_tokens=self._max_tokens,
            system=self._system,
            messages=list(self.history.messages),
            output_config={"effort": self._effort},
        )
        if self._fallbacks:
            stream_ctx = self._client.beta.messages.stream(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            stream_ctx = self._client.messages.stream(**kwargs)

        said = []
        with stream_ctx as stream:
            for text in stream.text_stream:
                said.append(text)
                yield text
            final = stream.get_final_message()
        if final.stop_reason == "refusal" and not said:
            fallback = "Prefiero no hablar de eso. ¿Hablamos de otra cosa?"
            said.append(fallback)
            yield fallback
        self.history.add("assistant", "".join(said) or "...")


class OllamaBrain:
    """A local model served by Ollama (https://ollama.com), on this or another machine."""

    def __init__(self, cfg: dict):
        b = cfg["brain"]
        self._url = b["ollama_url"].rstrip("/") + "/api/chat"
        self._model = b["ollama_model"]
        self._options = {"num_predict": b["max_tokens"]}
        self._system = build_system_prompt(cfg["persona"])
        self.history = Conversation(cfg["persona"]["max_history_turns"])

    def reply(self, user_text: str) -> Iterator[str]:
        import json
        import urllib.request

        self.history.add("user", user_text)
        body = {
            "model": self._model,
            "stream": True,
            "options": self._options,
            "messages": [{"role": "system", "content": self._system}, *self.history.messages],
        }
        req = urllib.request.Request(
            self._url, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        said = []
        with urllib.request.urlopen(req, timeout=120) as resp:
            for line in resp:
                if not line.strip():
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise RuntimeError(f"Ollama: {event['error']}")
                text = event.get("message", {}).get("content", "")
                if text:
                    said.append(text)
                    yield text
                if event.get("done"):
                    break
        self.history.add("assistant", "".join(said) or "...")


class EchoBrain:
    """No AI: repeats what it heard. Useful to test microphone and speaker."""

    def __init__(self, cfg: dict):
        self.history = Conversation(cfg["persona"]["max_history_turns"])

    def reply(self, user_text: str) -> Iterator[str]:
        yield f"Escuché: {user_text}"


def make_brain(cfg: dict) -> Brain:
    kind = cfg["brain"]["backend"]
    if kind == "ollama":
        return OllamaBrain(cfg)
    if kind == "anthropic":
        return ClaudeBrain(cfg)
    if kind == "echo":
        return EchoBrain(cfg)
    raise ValueError(f"Unknown brain.backend: {kind}")
