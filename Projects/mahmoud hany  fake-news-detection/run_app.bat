@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ================================
echo  Fake News Detection - starting
echo ================================
echo.
echo Checking Python...
python --version
if errorlevel 1 goto nopython
echo.
echo Installing requirements (this may take a few minutes the first time)...
python -m pip install -r requirements.txt
echo.
echo Starting the app. Leave this window open.
python -m streamlit run app.py
goto end
:nopython
echo.
echo Python is not installed or not on PATH.
echo Install it from python.org and tick "Add python.exe to PATH".
pause
:end
pause
