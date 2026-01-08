@echo off
echo ============================================================
echo Memory Chatbot Server - Debug Mode
echo ============================================================
echo.

REM CUDA 디버깅 모드 활성화
set CUDA_LAUNCH_BLOCKING=1

echo [설정] CUDA_LAUNCH_BLOCKING=1 (디버깅 모드)
echo [서버] GPU 모드로 실행합니다...
echo.

REM 서버 실행
python src/server.py

pause
