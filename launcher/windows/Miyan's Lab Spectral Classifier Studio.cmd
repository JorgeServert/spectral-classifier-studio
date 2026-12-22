@echo off
rem Starts Miyan's Lab Spectral Classifier Studio on Windows: double-click this file.
rem Nothing needs to be installed first. The first start downloads Python and the analysis packages
rem (a few minutes, needs internet); later starts take a few seconds. See launcher\windows\launch.ps1.
setlocal
set "STARTER=%~dp0launcher\windows\launch.ps1"
if not exist "%STARTER%" (
  echo.
  echo   Miyan's Lab Spectral Classifier Studio cannot start from here.
  echo.
  echo   Extract the whole zip file first: right-click it and choose "Extract All...",
  echo   then open the extracted folder and double-click this file again.
  echo.
  pause
  exit /b 1
)
start "" /min "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%STARTER%"
