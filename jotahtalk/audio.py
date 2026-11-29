"""Audio capture, voice activity detection and playback."""

from __future__ import annotations

import collections
import os
import subprocess
from typing import Iterator, Protocol

import numpy as np


class FrameSource(Protocol):
    sample_rate: int
    frame_samples: int

    def frames(self) -> Iterator[np.ndarray]: ...

    def drain(self) -> None:
        """Discard audio buffered so far."""
        ...

    def close(self) -> None: ...


class SoundDeviceSource:
    """Microphone frames (int16 mono) through PortAudio."""

    def __init__(self, sample_rate: int, frame_ms: int, device=None):
        import sounddevice as sd

        self.sample_rate = sample_rate
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self._stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self.frame_samples,
            device=device,
        )
        self._stream.start()

    def frames(self) -> Iterator[np.ndarray]:
        while True:
            data, _overflow = self._stream.read(self.frame_samples)
            yield data[:, 0].copy()

    def drain(self) -> None:
        avail = self._stream.read_available
        if avail:
            self._stream.read(avail)

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class AlsaSource:
    """Microphone frames read from ``arecord`` (no Python audio deps needed).

    Mono 16-bit is requested; if the capture device only offers 32-bit stereo
    frames, set ``audio.input_device`` to a ``plug`` device in ``asound.conf``.
    """

    def __init__(self, sample_rate: int, frame_ms: int, device=None):
        self.sample_rate = sample_rate
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        cmd = ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(sample_rate)]
        if device:
            cmd += ["-D", str(device)]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)

    def frames(self) -> Iterator[np.ndarray]:
        nbytes = self.frame_samples * 2
        assert self._proc.stdout is not None
        while True:
            chunk = self._proc.stdout.read(nbytes)
            if len(chunk) < nbytes:
                return
            yield np.frombuffer(chunk, dtype=np.int16)

    def drain(self) -> None:
        assert self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        os.set_blocking(fd, False)
        try:
            while os.read(fd, 65536):
                pass
        except BlockingIOError:
            pass
        finally:
            os.set_blocking(fd, True)

    def close(self) -> None:
        self._proc.terminate()


def open_source(cfg: dict) -> FrameSource:
    a = cfg["audio"]
    kind = a["input"]
    if kind == "sounddevice":
        return SoundDeviceSource(a["sample_rate"], a["frame_ms"], a["input_device"])
    if kind == "alsa":
        return AlsaSource(a["sample_rate"], a["frame_ms"], a["input_device"])
    raise ValueError(f"Unknown audio.input backend: {kind}")


def rms(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))


class VoiceActivityDetector:
    """Energy-based endpointing relative to an adaptive noise floor."""

    def __init__(self, frame_ms: int, start_threshold: float, min_speech_ms: int,
                 end_silence_ms: int, max_utterance_s: float):
        self.frame_ms = frame_ms
        self.start_threshold = start_threshold
        self.min_speech_frames = max(1, min_speech_ms // frame_ms)
        self.end_silence_frames = max(1, end_silence_ms // frame_ms)
        self.max_frames = int(max_utterance_s * 1000 / frame_ms)
        self.noise_floor = 100.0

    def calibrate(self, frames: Iterator[np.ndarray], seconds: float) -> float:
        n = max(1, int(seconds * 1000 / self.frame_ms))
        levels = [rms(next(frames)) for _ in range(n)]
        self.noise_floor = max(30.0, float(np.median(levels)))
        return self.noise_floor

    def utterance(self, frames: Iterator[np.ndarray]) -> np.ndarray | None:
        """Block until one utterance has been spoken and return its samples."""
        pre_roll: collections.deque = collections.deque(maxlen=self.min_speech_frames + 10)
        voiced_run = 0
        speech: list[np.ndarray] = []
        silence = 0
        in_speech = False
        for frame in frames:
            level = rms(frame)
            loud = level > self.noise_floor * self.start_threshold
            if not in_speech:
                pre_roll.append(frame)
                voiced_run = voiced_run + 1 if loud else 0
                if not loud:
                    # Slowly follow the background level while waiting.
                    self.noise_floor = 0.95 * self.noise_floor + 0.05 * max(30.0, level)
                if voiced_run >= self.min_speech_frames:
                    in_speech = True
                    speech = list(pre_roll)
                    silence = 0
                continue
            speech.append(frame)
            silence = 0 if loud else silence + 1
            if silence >= self.end_silence_frames or len(speech) >= self.max_frames:
                return np.concatenate(speech)
        return np.concatenate(speech) if speech else None


def push_to_talk(frames: Iterator[np.ndarray], sample_rate: int, frame_samples: int) -> np.ndarray:
    """Record from the first Enter press until the second one."""
    import threading

    input("[Enter] para hablar...")
    stop = threading.Event()
    threading.Thread(target=lambda: (input("[Enter] para terminar..."), stop.set()), daemon=True).start()
    chunks = []
    for frame in frames:
        chunks.append(frame)
        if stop.is_set():
            break
    return np.concatenate(chunks)


class Player(Protocol):
    def play(self, samples: np.ndarray, sample_rate: int) -> None: ...


class SoundDevicePlayer:
    def __init__(self, device=None, volume: float = 1.0):
        import sounddevice as sd

        self._sd = sd
        self.device = device
        self.volume = volume

    def play(self, samples: np.ndarray, sample_rate: int) -> None:
        data = _apply_volume(samples, self.volume)
        self._sd.play(data, sample_rate, device=self.device, blocking=True)


class AlsaPlayer:
    def __init__(self, device=None, volume: float = 1.0):
        self.device = device
        self.volume = volume

    def play(self, samples: np.ndarray, sample_rate: int) -> None:
        data = _apply_volume(samples, self.volume)
        cmd = ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(sample_rate)]
        if self.device:
            cmd += ["-D", str(self.device)]
        subprocess.run(cmd, input=data.tobytes(), check=False)


def _apply_volume(samples: np.ndarray, volume: float) -> np.ndarray:
    if volume == 1.0:
        return samples.astype(np.int16)
    scaled = samples.astype(np.float32) * volume
    return np.clip(scaled, -32768, 32767).astype(np.int16)


def open_player(cfg: dict) -> Player:
    a = cfg["audio"]
    kind = a["output"]
    if kind == "sounddevice":
        return SoundDevicePlayer(a["output_device"], a["volume"])
    if kind == "alsa":
        return AlsaPlayer(a["output_device"], a["volume"])
    raise ValueError(f"Unknown audio.output backend: {kind}")
