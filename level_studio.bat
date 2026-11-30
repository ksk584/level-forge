@echo off
cd /d "%~dp0"
set PYTHONPATH=src
python scripts\level_studio.py
pause
