@echo off
REM Fridge Rescue - double-click to install (first run only) and open the app.
cd /d "%~dp0"
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate
echo Installing requirements (first run takes a minute)...
pip install -q -r requirements.txt
echo Starting Fridge Rescue... your browser will open.
streamlit run src\app.py
pause
