@echo off
echo ================================
echo Memory Chatbot - Full Pipeline
echo ================================
echo.

REM 환경 활성화
call conda activate memory-chatbot

echo [1/4] Data Preprocessing
echo ================================
python src/preprocessing.py
if %errorlevel% neq 0 (
    echo Error in preprocessing!
    pause
    exit /b %errorlevel%
)

echo.
echo [2/4] Dataset Creation
echo ================================
python src/create_dataset.py
if %errorlevel% neq 0 (
    echo Error in dataset creation!
    pause
    exit /b %errorlevel%
)

echo.
echo [3/4] Model Training
echo ================================
echo This may take 1-3 hours...
python src/train.py
if %errorlevel% neq 0 (
    echo Error in training!
    pause
    exit /b %errorlevel%
)

echo.
echo [4/4] Starting Server
echo ================================
python src/server.py

pause
