#!/bin/bash
set -e

VENV_DIR=/data/venv
CACHE_DIR=/data/cache_audios
HF_HOME=/data/hf_models

export HF_HOME

mkdir -p "$CACHE_DIR" "$HF_HOME"

if [ ! -d "$VENV_DIR" ]; then
    echo "⏳ Criando venv em $VENV_DIR e instalando dependências..."
    python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/pip" install --upgrade pip
    "$VENV_DIR/bin/pip" install -r /app/requirements.txt
    echo "✅ Dependências instaladas!"
fi

source "$VENV_DIR/bin/activate"

# Garante que cache_audios aponta para o volume persistente
if [ ! -L /app/cache_audios ]; then
    rm -rf /app/cache_audios
    ln -s "$CACHE_DIR" /app/cache_audios
fi

exec python /app/server.py
