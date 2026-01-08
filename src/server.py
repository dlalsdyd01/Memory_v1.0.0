"""
FastAPI 기반 챗봇 서버
0.5초 내외 실시간 응답
"""

import time
from pathlib import Path
from typing import Optional, List
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn

from inference import ChatbotInference, find_latest_model


# ========== Request/Response 모델 ==========

class ChatRequest(BaseModel):
    message: str
    temperature: float = 0.7
    top_p: float = 0.9
    max_new_tokens: int = 256


class ChatResponse(BaseModel):
    response: str
    timestamp: str
    inference_time: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: Optional[str] = None
    device: str


# ========== FastAPI 앱 초기화 ==========

app = FastAPI(
    title="Memory Chatbot API",
    description="카카오톡 대화로 학습한 AI 말투 챗봇",
    version="1.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 정적 파일 제공
web_path = Path(__file__).parent.parent / "web"
if web_path.exists():
    app.mount("/static", StaticFiles(directory=str(web_path)), name="static")

# 전역 변수
chatbot: Optional[ChatbotInference] = None


# ========== Startup/Shutdown 이벤트 ==========

@app.on_event("startup")
async def startup_event():
    """서버 시작 시 모델 로드"""
    global chatbot

    print("\n" + "=" * 60)
    print("Memory Chatbot Server Starting...")
    print("=" * 60)

    # 학습된 모델 찾기
    model_path = find_latest_model()

    if model_path:
        print(f"\n학습된 모델 발견: {model_path}")
        adapter_path = model_path
    else:
        print("\n학습된 모델을 찾을 수 없습니다. 베이스 모델을 사용합니다.")
        adapter_path = None

    try:
        # Chatbot 초기화 (GPU 모드)
        chatbot = ChatbotInference(
            base_model_name="beomi/Llama-3-Open-Ko-8B",
            adapter_path=adapter_path,
            max_length=512,
            load_in_4bit=True,
            force_cpu=False  # GPU 사용
        )

        print("\n✓ 모델 로드 완료")
        print("✓ 서버 준비 완료")

    except Exception as e:
        print(f"\n✗ 모델 로드 실패: {str(e)}")
        print("서버를 베이스 모델 없이 시작합니다.")


@app.on_event("shutdown")
async def shutdown_event():
    """서버 종료 시 정리"""
    print("\n" + "=" * 60)
    print("Memory Chatbot Server Shutting Down...")
    print("=" * 60)


# ========== API 엔드포인트 ==========

@app.get("/")
async def root():
    """루트 엔드포인트 - 웹 UI 제공"""
    web_path = Path(__file__).parent.parent / "web" / "index.html"
    if web_path.exists():
        return FileResponse(web_path)
    else:
        return {
            "message": "Memory Chatbot API",
            "version": "1.0.0",
            "endpoints": {
                "health": "/health",
                "chat": "/chat (POST)",
                "docs": "/docs"
            }
        }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """서버 상태 확인"""
    if chatbot is None:
        return HealthResponse(
            status="unhealthy",
            model_loaded=False,
            device="unknown"
        )

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_path=chatbot.adapter_path,
        device=chatbot.device
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    챗봇 대화 엔드포인트

    Args:
        request: ChatRequest 객체
            - message: 사용자 메시지
            - temperature: 생성 온도 (0.0 ~ 2.0)
            - top_p: Nucleus sampling (0.0 ~ 1.0)
            - max_new_tokens: 최대 생성 토큰 수

    Returns:
        ChatResponse 객체
            - response: 챗봇 응답
            - timestamp: 응답 생성 시간
            - inference_time: 추론 시간 (초)
    """
    if chatbot is None:
        raise HTTPException(
            status_code=503,
            detail="모델이 로드되지 않았습니다. 서버를 다시 시작해주세요."
        )

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="메시지가 비어있습니다."
        )

    try:
        # 추론 시작
        start_time = time.time()

        print(f"\n[요청] 메시지: {request.message[:50]}...")
        print(f"[요청] 파라미터 - temp: {request.temperature}, top_p: {request.top_p}, max_tokens: {request.max_new_tokens}")

        response = chatbot.generate_response(
            user_message=request.message,
            temperature=request.temperature,
            top_p=request.top_p,
            max_new_tokens=request.max_new_tokens
        )

        # 추론 시간 계산
        inference_time = time.time() - start_time

        print(f"[완료] 추론 시간: {inference_time:.3f}초")

        return ChatResponse(
            response=response,
            timestamp=datetime.now().isoformat(),
            inference_time=round(inference_time, 3)
        )

    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"\n[서버 에러] {str(e)}")
        print(f"[서버 에러 상세]\n{error_trace}")

        raise HTTPException(
            status_code=500,
            detail=f"응답 생성 중 오류가 발생했습니다: {str(e)}\n상세 정보는 서버 로그를 확인하세요."
        )


@app.get("/model-info", response_model=dict)
async def get_model_info():
    """모델 정보 반환"""
    if chatbot is None:
        raise HTTPException(
            status_code=503,
            detail="모델이 로드되지 않았습니다."
        )

    return {
        "base_model": chatbot.base_model_name,
        "adapter_path": chatbot.adapter_path,
        "device": chatbot.device,
        "max_length": chatbot.max_length,
        "load_in_4bit": chatbot.load_in_4bit
    }


# ========== 서버 실행 ==========

def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: bool = False
):
    """서버 실행"""
    print("\n" + "=" * 60)
    print("Starting Memory Chatbot Server")
    print("=" * 60)
    print(f"Host: {host}")
    print(f"Port: {port}")
    print(f"API Docs: http://localhost:{port}/docs")
    print("=" * 60 + "\n")

    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    run_server()
