@echo off
cd /d "%~dp0"
if not exist .venv ( python -m venv .venv )
call .venv\Scripts\activate.bat
pip install -r requirements.txt
echo.
echo Iniciando a IA em http://0.0.0.0:8000  (Ctrl+C para parar)
uvicorn app:app --host 0.0.0.0 --port 8000
pause
