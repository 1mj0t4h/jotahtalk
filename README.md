# jotahtalk

Algoritmo para hacer hablar a cualquier objeto. Le das una personalidad ("eres una taza de café gruñona", "eres una planta que siempre tiene sed") y el objeto **escucha**, **piensa** y **responde con voz**, en una conversación continua.

```
micrófono ─► detección de voz ─► voz a texto ─► cerebro (LLM) ─► texto a voz ─► altavoz
                                                       │
                                          hooks de estado (luces, pantalla, motores…)
```

## Cómo funciona

1. **Escuchar**: calibra el ruido de fondo y detecta cuándo empiezas y terminas de hablar (o modo *push-to-talk* con Enter).
2. **Entender**: transcribe tu voz a texto (offline con Vosk o faster-whisper, o en la nube).
3. **Pensar**: un modelo de lenguaje (local con Ollama, o Claude en la nube) responde en el papel del objeto, con frases cortas pensadas para ser dichas en voz alta y memoria de los últimos turnos.
4. **Hablar**: la respuesta se va diciendo frase por frase mientras se genera, así el objeto empieza a hablar antes de terminar de pensar.
5. **Avisar**: en cada cambio de estado (`idle`, `listening`, `thinking`, `speaking`) puede ejecutar un comando tuyo, para que el objeto "reaccione" físicamente.

Opcionalmente puedes poner una **palabra de activación**: el objeto solo responde cuando lo llamas por su nombre y luego se queda atento unos segundos.

## Instalación

Requiere Python 3.10+.

```bash
git clone https://github.com/1mj0t4h/jotahtalk && cd jotahtalk
python -m venv .venv && . .venv/bin/activate
pip install -e ".[audio,vosk]"

# Voz offline sencilla (Debian/Ubuntu)
sudo apt install espeak-ng libportaudio2

# Modelo de reconocimiento de voz en español (~40 MB)
mkdir -p models && cd models
wget https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip && unzip vosk-model-small-es-0.42.zip
cd ..

# Cerebro local: instala Ollama (https://ollama.com) y descarga un modelo
ollama pull llama3.2

cp config.example.yaml config.yaml
```

### En Windows

```powershell
git clone https://github.com/1mj0t4h/jotahtalk; cd jotahtalk
py -m venv .venv; .venv\Scripts\activate
pip install -e ".[audio,vosk,system-voice]"
copy config.example.yaml config.yaml   # pon tts.backend: system y tts.voice: spanish
```

El audio sale por el dispositivo de salida predeterminado de Windows, así que funciona igual con parlantes Bluetooth.

## Uso

```bash
jotahtalk -c config.yaml                 # conversación por voz, manos libres
jotahtalk -c config.yaml --text          # escribe en vez de hablar (responde con voz)
jotahtalk -c config.yaml --text --mute   # todo en texto, ideal para probar la personalidad
jotahtalk -c config.yaml --say "Hola"    # prueba solo el altavoz
jotahtalk --list-devices                 # lista micrófonos y altavoces
```

Para probar micrófono y altavoz sin gastar API, usa el cerebro de eco: `JOTAHTALK__BRAIN__BACKEND=echo jotahtalk -c config.yaml`.

## Configuración

Todo está en `config.yaml` (ver [`config.example.yaml`](config.example.yaml)). Cualquier valor se puede sobrescribir con variables de entorno `JOTAHTALK__SECCION__CLAVE`.

| Pieza | Opciones | Notas |
|---|---|---|
| `brain.backend` | `ollama`, `anthropic`, `echo` | Ollama local (puede estar en otra máquina de la red) o Claude (`pip install -e ".[claude]"` y `ANTHROPIC_API_KEY`) |
| `stt.backend` | `vosk`, `faster_whisper`, `openai` | Vosk es el más ligero; Whisper es más preciso |
| `tts.backend` | `espeak`, `system`, `piper`, `openai` | espeak es sintético y diminuto; `system` usa las voces del sistema operativo (`pip install -e ".[system-voice]"`); piper suena natural y es offline |
| `audio.input` / `audio.output` | `sounddevice`, `alsa` | `alsa` usa `arecord`/`aplay`, sin dependencias de Python |
| `listen.mode` | `vad`, `push` | manos libres o Enter para hablar |
| `listen.wake_word` | texto o `null` | responde solo cuando lo llaman |
| `hooks.on_state` | comando | `{state}` se reemplaza por el estado actual |

### Personalidad

La personalidad es solo texto: cambia `persona.name`, `persona.description` y `persona.greeting` y tendrás otro objeto.

```yaml
persona:
  name: Cactus
  description: >
    Eres un cactus filosófico que vive en una ventana. Hablas despacio,
    das consejos de paciencia y odias que te rieguen demasiado.
  greeting: "Mmm... visitas. Qué raro."
```

### Hooks de estado

`hooks.on_state` permite conectar el algoritmo con cualquier cosa: encender una luz mientras escucha, animar una cara mientras habla, mover algo mientras piensa. Ver [`examples/on_state.sh`](examples/on_state.sh).

### Arrancar al encender

```ini
# /etc/systemd/system/jotahtalk.service
[Unit]
Description=jotahtalk
After=network-online.target sound.target

[Service]
WorkingDirectory=/home/pi/jotahtalk
ExecStart=/home/pi/jotahtalk/.venv/bin/jotahtalk -c config.yaml
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now jotahtalk
```

## Desarrollo

```bash
pip install -e ".[dev]"
pytest
```

## Licencia

MIT
