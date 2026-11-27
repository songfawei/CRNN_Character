@echo off
chcp 65001 >nul
cd /d "%~dp0"
title CRNN Training - Plate Number OCR

echo ================================================================
echo   CRNN Plate-Number OCR  -  Training
echo   config : crnn\config\default.yaml
echo   output : crnn_runs\
echo ================================================================
echo.

.venv\Scripts\python.exe -m crnn.train %*
set RC=%ERRORLEVEL%

echo.
echo ================================================================
if "%RC%"=="0" (
    echo   Done. Press any key to close.
) else (
    echo   FAILED with exit code %RC%. Scroll up for the error.
    echo   Press any key to close.
)
echo ================================================================
pause >nul
