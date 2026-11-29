import numpy as np

from jotahtalk.app import Talker, WakeGate, speak_stream
from jotahtalk.audio import VoiceActivityDetector
from jotahtalk.brain import Conversation, build_system_prompt, split_sentences
from jotahtalk.config import DEFAULTS, load_config
from jotahtalk.stt import to_wav_bytes
from jotahtalk.tts import read_wav


def test_env_override():
    cfg = load_config(environ={"JOTAHTALK__TTS__BACKEND": "piper", "JOTAHTALK__AUDIO__VOLUME": "0.5"})
    assert cfg["tts"]["backend"] == "piper"
    assert cfg["audio"]["volume"] == 0.5
    assert DEFAULTS["tts"]["backend"] == "espeak"


def test_yaml_merge(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("persona:\n  name: Lámpara\n", encoding="utf-8")
    cfg = load_config(p, environ={})
    assert cfg["persona"]["name"] == "Lámpara"
    assert cfg["persona"]["language"] == "es"


def test_split_sentences_streaming():
    deltas = ["Hola, soy una ", "lámpara. ¿Quieres", " luz? Claro que sí", "!"]
    assert list(split_sentences(deltas)) == ["Hola, soy una lámpara.", "¿Quieres luz?", "Claro que sí!"]


def test_conversation_trims_pairs():
    c = Conversation(max_turns=2)
    for i in range(5):
        c.add("user", f"u{i}")
        c.add("assistant", f"a{i}")
    assert [m["content"] for m in c.messages] == ["u3", "a3", "u4", "a4"]
    assert c.messages[0]["role"] == "user"


def test_system_prompt_uses_persona():
    prompt = build_system_prompt(DEFAULTS["persona"] | {"name": "Silla"})
    assert "Silla" in prompt


def test_wake_gate():
    gate = WakeGate("taza", window_s=10)
    assert gate.accept("qué hora es") is None
    assert gate.accept("Taza, qué hora es") == "qué hora es"
    assert gate.accept("oye TAZA") == "oye"
    assert gate.accept("y mañana") == "y mañana"
    assert WakeGate(None, 10).accept("hola") == "hola"


def test_vad_finds_utterance():
    frame = 480
    quiet = [np.full(frame, 10, dtype=np.int16) for _ in range(20)]
    loud = [(np.sin(np.arange(frame)) * 5000).astype(np.int16) for _ in range(30)]
    vad = VoiceActivityDetector(30, 3.0, 90, 300, 15)
    frames = iter(quiet + loud + quiet + quiet)
    vad.calibrate(frames, 0.3)
    out = vad.utterance(frames)
    assert out is not None and len(out) >= 30 * frame


def test_wav_roundtrip():
    samples = (np.arange(1000) % 200 - 100).astype(np.int16)
    back, rate = read_wav(to_wav_bytes(samples, 22050))
    assert rate == 22050 and np.array_equal(back, samples)


class FakeSynth:
    def synthesize(self, text):
        return np.zeros(10, dtype=np.int16), 16000


class FakePlayer:
    def __init__(self):
        self.count = 0

    def play(self, samples, rate):
        self.count += 1


class FakeBrain:
    def reply(self, text):
        yield from ["Soy una mesa. ", "Me gusta ", "que me pongan cosas."]


def test_speak_stream_plays_each_sentence():
    player = FakePlayer()
    states = []
    text = speak_stream(FakeBrain().reply("hola"), FakeSynth(), player, states.append)
    assert player.count == 2
    assert text == "Soy una mesa. Me gusta que me pongan cosas."
    assert "speaking" in states


def test_talker_respond_text_only(capsys):
    t = Talker(load_config(environ={}), FakeBrain())
    assert t.respond("hola").startswith("Soy una mesa.")


def test_ollama_brain_streams(monkeypatch):
    import io
    import json
    import urllib.request

    from jotahtalk.brain import OllamaBrain

    lines = [
        {"message": {"content": "Hola, "}, "done": False},
        {"message": {"content": "soy una lámpara."}, "done": False},
        {"message": {"content": ""}, "done": True},
    ]
    sent = {}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        sent["url"] = req.full_url
        sent["body"] = json.loads(req.data)
        return Resp(b"\n".join(json.dumps(x).encode() for x in lines))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    cfg = load_config(environ={"JOTAHTALK__BRAIN__OLLAMA_URL": "http://192.168.1.5:11434/"})
    brain = OllamaBrain(cfg)
    assert "".join(brain.reply("hola")) == "Hola, soy una lámpara."
    assert sent["url"] == "http://192.168.1.5:11434/api/chat"
    assert sent["body"]["messages"][0]["role"] == "system"
    assert brain.history.messages[-1] == {"role": "assistant", "content": "Hola, soy una lámpara."}
