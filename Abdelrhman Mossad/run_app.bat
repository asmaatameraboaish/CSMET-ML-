@echo off
REM Double click to run the waste classifier app
cd /d "%~dp0"
if not exist .venv (
    py -m venv .venv
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)
streamlit run app.py
pause
