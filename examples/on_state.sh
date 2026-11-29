#!/usr/bin/env sh
# Ejemplo de hook: recibe el estado actual como primer argumento.
# Reemplaza los echo por lo que quieras (luces, sonidos, pantalla, motores...).
case "$1" in
  idle)      echo "[hook] en reposo" ;;
  listening) echo "[hook] escuchando" ;;
  thinking)  echo "[hook] pensando" ;;
  speaking)  echo "[hook] hablando" ;;
esac
