# Memory - AI 말투 챗봇

카카오톡 대화 데이터로 학습하는 개인 맞춤형 AI 챗봇

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/python-3.9-green)
![PyTorch](https://img.shields.io/badge/pytorch-2.0+-red)
![License](https://img.shields.io/badge/license-MIT-yellow)

## 프로젝트 개요

**Memory**는 카카오톡 대화 내보내기 데이터를 활용하여 특정 인물의 말투와 표현 방식을 학습하고 재현하는 AI 챗봇입니다.

### 주요 기능

- 카카오톡 대화 데이터 전처리 및 학습
- Llama-3-Korean 8B 모델 기반 미세 조정 (QLoRA)
- FastAPI 기반 실시간 응답 서버 (0.5초 내외)
- 직관적인 웹 UI 인터페이스
- RTX 3050 (4GB VRAM) 최적화

### 기술 스택

- **모델**: Llama-3-Open-Ko-8B
- **학습**: QLoRA (4-bit quantization)
- **서버**: FastAPI
- **프론트엔드**: HTML/CSS/JavaScript

---

## 시스템 요구사항

### 하드웨어
- **GPU**: NVIDIA RTX 3050 (4GB VRAM) 이상
- **RAM**: 16GB 이상 권장
- **저장공간**: 20GB 이상

### 소프트웨어
- **OS**: Windows 10/11, Linux
- **Python**: 3.9
- **CUDA**: 11.8
- **Miniconda**: 최신 버전

---

## 설치 방법

### 1. 저장소 클론

```bash
cd C:\dev
git clone [repository-url] Memory
cd Memory
```

### 2. Conda 환경 설정

**Windows**:
```bash
setup.bat
```

**Linux/Mac**:
```bash
# Conda 환경 생성
conda create -n memory-chatbot python=3.9 -y
conda activate memory-chatbot

# PyTorch 설치 (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 나머지 라이브러리 설치
pip install -r requirements.txt
```

### 3. 환경 활성화

```bash
conda activate memory-chatbot
```

---

## 사용 방법

### STEP 1: 카카오톡 대화 데이터 준비

1. 카카오톡에서 대화방 선택
2. 메뉴 > **대화 내보내기** > **텍스트로 저장**
3. 저장된 `.txt` 파일을 `data/raw/` 폴더에 복사

```
Memory/
└── data/
    └── raw/
        └── kakaotalk_chat.txt  <- 여기에 저장
```

### STEP 2: 데이터 전처리

```bash
python src/preprocessing.py
```

실행 후 입력사항:
- 파일 이름: `kakaotalk_chat.txt`
- 학습 대상 인물 이름: 예) `김지훈`

출력:
- `data/processed/processed_kakaotalk_chat.json`

### STEP 3: 학습 데이터셋 생성

```bash
python src/create_dataset.py
```

출력:
- `data/dataset/train_[timestamp].jsonl`
- `data/dataset/val_[timestamp].jsonl`

### STEP 4: 모델 학습

```bash
python src/train.py
```

학습 설정:
- **Epochs**: 3
- **Batch Size**: 1
- **Gradient Accumulation**: 8
- **Learning Rate**: 2e-4
- **LoRA Rank**: 16

학습 시간: 데이터 크기에 따라 1-3시간 (RTX 3050 기준)

출력:
- `models/memory-chatbot-[timestamp]/final_model/`

### STEP 5: 추론 테스트

```bash
python src/inference.py
```

대화형 콘솔에서 챗봇과 대화할 수 있습니다.

### STEP 6: 서버 실행

```bash
python src/server.py
```

서버가 시작되면:
- **웹 UI**: http://localhost:8000
- **API 문서**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

---

## 프로젝트 구조

```
Memory/
├── data/
│   ├── raw/              # 원본 카카오톡 txt 파일
│   ├── processed/        # 전처리된 JSON 파일
│   └── dataset/          # 학습용 JSONL 데이터셋
│
├── src/
│   ├── preprocessing.py  # 데이터 전처리
│   ├── create_dataset.py # 데이터셋 생성
│   ├── train.py          # 모델 학습
│   ├── inference.py      # 추론
│   └── server.py         # FastAPI 서버
│
├── models/               # 학습된 모델 저장
├── web/                  # 웹 UI
├── notebooks/            # Jupyter 노트북
│
├── requirements.txt      # Python 패키지
├── environment.yml       # Conda 환경
├── setup.bat             # Windows 설치 스크립트
└── README.md
```

---

## API 사용 예시

### 챗봇 대화 API

**Request**:
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "오늘 뭐해?",
    "temperature": 0.7,
    "top_p": 0.9,
    "max_new_tokens": 256
  }'
```

**Response**:
```json
{
  "response": "집에서 쉬고 있어~ 너는?",
  "timestamp": "2024-01-15T14:30:00",
  "inference_time": 0.485
}
```

### Python 클라이언트 예시

```python
import requests

url = "http://localhost:8000/chat"
data = {
    "message": "안녕?",
    "temperature": 0.7
}

response = requests.post(url, json=data)
result = response.json()

print(f"Bot: {result['response']}")
print(f"추론 시간: {result['inference_time']}초")
```

---

## 성능 최적화

### RTX 3050 (4GB VRAM) 최적화

1. **4-bit Quantization (QLoRA)**
   - 메모리 사용량을 1/4로 감소
   - 성능 손실 최소화

2. **Gradient Checkpointing**
   - 메모리 효율성 향상

3. **Gradient Accumulation**
   - 작은 배치 크기로 큰 배치 효과

4. **Mixed Precision Training (FP16)**
   - 학습 속도 향상

### 메모리 부족 시 대처

`src/train.py`에서 다음 설정 조정:

```python
trainer.train(
    batch_size=1,              # 1로 유지
    gradient_accumulation_steps=4,  # 8 → 4로 감소
    max_length=256,            # 512 → 256로 감소
)
```

---

## 문제 해결

### GPU 인식 안됨

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

False가 나오면:
1. NVIDIA 드라이버 최신 버전 설치
2. CUDA 11.8 설치 확인
3. PyTorch 재설치

### Out of Memory 오류

1. 배치 크기 감소
2. 최대 길이 감소 (`max_length=256`)
3. Gradient accumulation 감소

### 서버 연결 실패

1. 방화벽 확인
2. 포트 8000 사용 중인지 확인
3. 서버 로그 확인

---

## 향후 계획

- [ ] 전용 모바일 앱 출시
- [ ] 다양한 메신저 플랫폼 확장
- [ ] TTS 음성 합성 기술 결합
- [ ] 실시간 감정 분석 기능 추가
- [ ] Docker 컨테이너화
- [ ] 클라우드 배포 지원

---

## 라이선스

MIT License

---

## 기여자

- **김지훈** (Kim Ji Hoon)
- **이민용** (Lee Minyong)

---

## 문의

문제가 발생하거나 제안사항이 있으시면 이슈를 등록해주세요.

---

## 참고자료

- [Llama 3 Model](https://huggingface.co/meta-llama/Meta-Llama-3-8B)
- [Llama-3-Open-Ko-8B](https://huggingface.co/beomi/Llama-3-Open-Ko-8B)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [PEFT Documentation](https://huggingface.co/docs/peft)

---

**Made with by Team Memory**
