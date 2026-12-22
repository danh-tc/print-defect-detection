@echo off
rem Wrapper so setup.ps1 runs without changing the PowerShell execution policy.
rem Usage: setup.bat [-SkipDownload]
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
exit /b %ERRORLEVEL%
