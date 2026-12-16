@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
echo Keep this window open while using IntentDesk. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.port 8512 --server.headless false --browser.serverAddress localhost --browser.gatherUsageStats false
if errorlevel 1 pause

