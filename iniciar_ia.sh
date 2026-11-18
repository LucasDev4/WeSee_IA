#!/usr/bin/env bash
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "Iniciando a IA em http://0.0.0.0:8000  (Ctrl+C para parar)"
exec uvicorn app:app --host 0.0.0.0 --port 8000
