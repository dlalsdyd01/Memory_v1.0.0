@echo off
echo ================================
echo Memory Chatbot Setup (Windows)
echo Python 3.9 + RTX 3050
echo ================================

echo.
echo [1/4] Creating conda environment...
call conda create -n memory-chatbot python=3.9 -y

echo.
echo [2/4] Activating environment...
call conda activate memory-chatbot

echo.
echo [3/4] Installing PyTorch with CUDA 11.8 (for RTX 3050)...
call pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo.
echo [4/4] Installing other dependencies...
call pip install -r requirements.txt

echo.
echo ================================
echo Setup completed successfully!
echo ================================
echo.
echo To activate the environment, run:
echo   conda activate memory-chatbot
echo.
pause
