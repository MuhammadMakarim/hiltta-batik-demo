@echo off
cd /d "%~dp0"
echo Memulai Streamlit Generator Batik HILTTA (GPU Lokal Offline)...
if exist ".venv_directml\Scripts\python.exe" (
    set HF_HUB_OFFLINE=1
    set TRANSFORMERS_OFFLINE=1
    ".venv_directml\Scripts\python.exe" -m streamlit run app_streamlit.py --server.fileWatcherType none --browser.gatherUsageStats false
) else (
    echo [ERROR] Environment .venv_directml belum ditemukan!
    pause
)
