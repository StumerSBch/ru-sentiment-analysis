@echo off
setlocal
cd /d "%~dp0"
if exist ".venv05\Scripts\python.exe" goto start
py -3.13 -m venv .venv05
if errorlevel 1 py -3.12 -m venv .venv05
if errorlevel 1 goto fail
:start
if exist ".venv05\ready05" goto serve
".venv05\Scripts\python.exe" -m pip install -r requirements-05.txt
if errorlevel 1 goto fail
echo OK>".venv05\ready05"
:serve
".venv05\Scripts\python.exe" -m streamlit run app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false --server.maxUploadSize=5
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python 3.13 or 3.12 and README_05.md
pause
exit /b 1
