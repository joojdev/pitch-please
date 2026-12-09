#!/usr/bin/env bash
# Pitch Please - instala o que falta e abre o estudio em http://localhost:8000
set -e
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Falta o uv. Instale com:  sudo pacman -S uv"; exit 1; }
command -v ffmpeg >/dev/null || echo "Aviso: sem ffmpeg so abro wav/flac/mp3/ogg. Para m4a:  sudo pacman -S ffmpeg"
command -v deno >/dev/null || echo "Aviso: sem deno o download por link do YouTube falha. Instale com:  sudo pacman -S deno"
uv sync            # 1a vez: baixa Python 3.11 e as dependencias (~2 GB)
PORT="${PORT:-8000}"
(sleep 3; xdg-open "http://localhost:$PORT" >/dev/null 2>&1 || true) &
echo "Abrindo http://localhost:$PORT  (Ctrl+C para fechar)"
PORT="$PORT" exec uv run python app.py
