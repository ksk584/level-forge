@echo off
setlocal
title LevelForge - Animated Game

cd /d "%~dp0"
set PYTHONPATH=src

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH.
    pause
    exit /b 1
)

if /i "%~1"=="tk" (
    python -m levelforge play --size 7 --mix --seed %RANDOM% --tk
    goto :eof
)

if /i "%~1"=="studio" (
    python scripts\level_studio.py
    goto :eof
)

if /i "%~1"=="1" (
    python -m levelforge play --size 7 --boxes 1 --seed %RANDOM%
    goto :eof
)

:: Default: immediately launch the animated browser game (7x7 mixed crates + trained PPO agent)
python -m levelforge play --size 7 --mix --seed %RANDOM%
if errorlevel 1 pause
