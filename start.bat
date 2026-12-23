@echo off
rem One-click start for the demo: server + browser (browser opens once the models have loaded)
cd /d "%~dp0"
start "" /min cmd /c "timeout /t 12 /nobreak >nul & start http://localhost:8000"
.venv\Scripts\python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
