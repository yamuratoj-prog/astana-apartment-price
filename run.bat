@echo off
rem Двойной клик по файлу запускает весь проект (обходит запрет на запуск .ps1).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
if errorlevel 1 pause
