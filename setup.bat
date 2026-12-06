@echo off
setlocal
pushd "%~dp0"
py -3.11 -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip || goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
 echo Setup complete. Run start.bat.
popd
pause
exit /b 0
:fail
echo Setup failed. Install 64-bit Python 3.11 and check the error above.
popd
pause
exit /b 1
