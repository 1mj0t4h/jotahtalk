"""Command line entry point: ``python -m jotahtalk``."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jotahtalk", description="Haz que cualquier objeto hable.")
    parser.add_argument("-c", "--config", help="archivo YAML de configuración")
    parser.add_argument("--text", action="store_true", help="conversar escribiendo (sin micrófono)")
    parser.add_argument("--mute", action="store_true", help="no reproducir voz (solo texto)")
    parser.add_argument("--say", metavar="TEXTO", help="decir un texto y salir (prueba de altavoz)")
    parser.add_argument("--list-devices", action="store_true", help="mostrar dispositivos de audio")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return 0

    cfg = load_config(args.config)

    from .app import Talker
    from .brain import make_brain

    synthesizer = player = None
    if not args.mute:
        from .audio import open_player
        from .tts import make_synthesizer

        synthesizer, player = make_synthesizer(cfg), open_player(cfg)

    if args.say:
        Talker(cfg, brain=None, synthesizer=synthesizer, player=player).say(args.say)
        return 0

    brain = make_brain(cfg)
    if args.text:
        Talker(cfg, brain, synthesizer=synthesizer, player=player).run_text()
        return 0

    from .audio import open_source
    from .stt import make_transcriber

    source = open_source(cfg)
    talker = Talker(cfg, brain, transcriber=make_transcriber(cfg), synthesizer=synthesizer,
                    player=player, source=source)
    try:
        talker.run_voice()
    except KeyboardInterrupt:
        print()
    finally:
        talker.on_state("idle")
        source.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
