"""Main loop: listen -> transcribe -> think -> speak."""

from __future__ import annotations

import logging
import queue
import shlex
import subprocess
import threading
import time
import unicodedata

from .brain import Brain, split_sentences

log = logging.getLogger("jotahtalk")

STATES = ("idle", "listening", "thinking", "speaking")


class StateHook:
    """Announces state changes (for lights, displays, motors... anything)."""

    def __init__(self, command: str | None):
        self.command = command
        self.state = None

    def __call__(self, state: str) -> None:
        if state == self.state:
            return
        self.state = state
        log.info("estado: %s", state)
        if self.command:
            try:
                subprocess.Popen(shlex.split(self.command.replace("{state}", state)))
            except OSError as exc:
                log.warning("hook failed: %s", exc)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


class WakeGate:
    """Optional wake word: only react when called by name, then stay awake for a while."""

    def __init__(self, wake_word: str | None, window_s: float):
        self.word = normalize(wake_word) if wake_word else None
        self.window_s = window_s
        self.awake_until = 0.0

    def accept(self, text: str) -> str | None:
        if not self.word:
            return text
        now = time.monotonic()
        norm = normalize(text)
        if self.word in norm:
            self.awake_until = now + self.window_s
            words = [w for w in text.split() if normalize(w).strip(" ,.!?¡¿") != self.word]
            rest = " ".join(words).strip(" ,.!?¡¿")
            return rest or "hola"
        if now < self.awake_until:
            self.awake_until = now + self.window_s
            return text
        return None


def speak_stream(deltas, synthesizer, player, on_state) -> str:
    """Synthesize sentence N+1 while sentence N is playing."""
    clips: queue.Queue = queue.Queue(maxsize=2)
    spoken: list[str] = []
    errors: list[BaseException] = []

    def produce():
        try:
            for sentence in split_sentences(deltas):
                spoken.append(sentence)
                clips.put(synthesizer.synthesize(sentence))
        except BaseException as exc:  # surface errors from the worker thread
            errors.append(exc)
        finally:
            clips.put(None)

    worker = threading.Thread(target=produce, daemon=True)
    worker.start()
    while True:
        item = clips.get()
        if item is None:
            break
        on_state("speaking")
        samples, rate = item
        player.play(samples, rate)
    worker.join()
    if errors:
        raise errors[0]
    return " ".join(spoken)


class Talker:
    def __init__(self, cfg: dict, brain: Brain, transcriber=None, synthesizer=None,
                 player=None, source=None):
        self.cfg = cfg
        self.brain = brain
        self.transcriber = transcriber
        self.synthesizer = synthesizer
        self.player = player
        self.source = source
        self.on_state = StateHook(cfg["hooks"]["on_state"])
        lc = cfg["listen"]
        self.gate = WakeGate(lc["wake_word"], lc["awake_window_s"])

    def say(self, text: str) -> None:
        if self.synthesizer and self.player:
            speak_stream(iter([text]), self.synthesizer, self.player, self.on_state)
        print(f"{self.cfg['persona']['name']}: {text}")

    def respond(self, heard: str) -> str:
        self.on_state("thinking")
        deltas = self.brain.reply(heard)
        if self.synthesizer and self.player:
            answer = speak_stream(deltas, self.synthesizer, self.player, self.on_state)
        else:
            answer = "".join(deltas).strip()
        print(f"{self.cfg['persona']['name']}: {answer}")
        self.on_state("idle")
        return answer

    def run_text(self) -> None:
        """Keyboard conversation (no microphone); speaks if a voice is configured."""
        greeting = self.cfg["persona"].get("greeting")
        if greeting:
            self.say(greeting)
        while True:
            try:
                heard = input("tú: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if heard:
                self.respond(heard)

    def run_voice(self) -> None:
        from .audio import VoiceActivityDetector, push_to_talk

        a, lc = self.cfg["audio"], self.cfg["listen"]
        frames = self.source.frames()
        vad = VoiceActivityDetector(a["frame_ms"], lc["start_threshold"], lc["min_speech_ms"],
                                    lc["end_silence_ms"], lc["max_utterance_s"])
        if lc["mode"] == "vad":
            floor = vad.calibrate(frames, lc["calibrate_s"])
            log.info("ruido de fondo: %.0f", floor)

        greeting = self.cfg["persona"].get("greeting")
        if greeting:
            self.say(greeting)
        self.on_state("idle")

        while True:
            self.on_state("listening")
            if lc["mode"] == "push":
                samples = push_to_talk(frames, self.source.sample_rate, self.source.frame_samples)
            else:
                samples = vad.utterance(frames)
            if samples is None:
                return
            self.on_state("thinking")
            heard = self.transcriber.transcribe(samples, self.source.sample_rate)
            if not heard:
                continue
            print(f"tú: {heard}")
            heard = self.gate.accept(heard)
            if heard is None:
                continue
            self.respond(heard)
            # Drop audio captured while we were speaking so we don't hear ourselves.
            self.source.drain()
