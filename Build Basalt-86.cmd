@echo off
setlocal
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Build-Basalt.ps1" %*
set "result=%errorlevel%"
if "%~1"=="" pause
exit /b %result%
