@echo off
cd /d "%~dp0"
echo Memulai Server Generasi Batik HILTTA (GPU Lokal Offline)...
if exist ".venv_directml\Scripts\python.exe" (
    start "" http://127.0.0.1:8000
    ".venv_directml\Scripts\python.exe" server_lokal.py
) else (
    echo [ERROR] Environment .venv_directml belum ditemukan!
    pause
)
