"""
학습된 모델을 사용한 추론 스크립트
"""

import os
import time
import torch
from pathlib import Path
from typing import Optional, List, Dict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel

# CUDA 디버깅을 위한 환경 변수 설정
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


class ChatbotInference:
    def __init__(
        self,
        base_model_name: str = "beomi/Llama-3-Open-Ko-8B",
        adapter_path: Optional[str] = None,
        max_length: int = 512,
        load_in_4bit: bool = True,
        force_cpu: bool = False
    ):
        self.base_model_name = base_model_name
        self.adapter_path = adapter_path
        self.max_length = max_length

        # force_cpu가 True이면 CPU 강제 사용
        if force_cpu:
            self.device = "cpu"
            self.load_in_4bit = False  # CPU에서는 4bit 양자화 불가
            print(f"\n{'='*60}")
            print(f"Memory Chatbot Inference (CPU Mode)")
            print(f"{'='*60}")
            print(f"디바이스: {self.device} (강제 설정)")
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.load_in_4bit = load_in_4bit if self.device == "cuda" else False
            print(f"\n{'='*60}")
            print(f"Memory Chatbot Inference")
            print(f"{'='*60}")
            print(f"디바이스: {self.device}")

        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            print(f"🚀 GPU 모드 활성화!")
            print(f"   - GPU 이름: {gpu_name}")
            print(f"   - GPU 메모리: {total_memory:.2f} GB (현재 사용: {allocated:.2f} GB)")
            print(f"   - 4bit 양자화: {'✓ 활성화' if self.load_in_4bit else '✗ 비활성화'}")

            # RTX 3050 감지 시 최적화 안내
            if "3050" in gpu_name:
                print(f"\n💡 RTX 3050 감지!")
                print(f"   - 4bit 양자화로 메모리 최적화됨")
                print(f"   - 예상 VRAM 사용량: 4-5 GB")
                print(f"   - 추론 속도: 30-50 tokens/sec (예상)")
        else:
            print(f"⚠ CPU 모드로 실행됩니다")
            print(f"   - 속도가 매우 느릴 수 있습니다")
            print(f"   - GPU를 사용하려면 CUDA를 설치하세요")

        # 모델과 토크나이저 로드
        self.load_model_and_tokenizer()

    def load_model_and_tokenizer(self):
        """모델과 토크나이저 로드"""
        print("\n모델과 토크나이저 로드 중...")

        # 토크나이저 로드 (항상 베이스 모델에서 로드)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
            use_fast=True  # Fast tokenizer 사용
        )

        # Special tokens 명확히 설정
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        print(f"✓ 토크나이저 로드 완료")
        print(f"  - vocab_size: {self.tokenizer.vocab_size}")
        print(f"  - pad_token_id: {self.tokenizer.pad_token_id}")
        print(f"  - eos_token_id: {self.tokenizer.eos_token_id}")
        print(f"  - bos_token_id: {self.tokenizer.bos_token_id}")

        # 모델 로드
        if self.load_in_4bit and self.device == "cuda":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16
            )
        else:
            # CPU 모드 또는 양자화 없음
            self.model = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                device_map={"": "cpu"} if self.device == "cpu" else "auto",
                trust_remote_code=True,
                torch_dtype=torch.float32 if self.device == "cpu" else torch.float16,
                low_cpu_mem_usage=True
            )

        print(f"✓ 베이스 모델 로드 완료")

        # 모델 vocab_size 확인
        model_vocab_size = self.model.config.vocab_size
        print(f"  - 모델 vocab_size: {model_vocab_size}")

        # 토크나이저와 모델 vocab_size 일치 확인 및 임베딩 resize
        if self.tokenizer.vocab_size != model_vocab_size:
            print(f"⚠ 경고: 토크나이저 vocab_size({self.tokenizer.vocab_size})와 모델 vocab_size({model_vocab_size})가 다릅니다.")
            print(f"  모델 임베딩을 토크나이저에 맞게 resize합니다...")
            self.model.resize_token_embeddings(len(self.tokenizer))
            print(f"✓ 모델 임베딩 resize 완료: {len(self.tokenizer)}")

        # Adapter 로드 (LoRA)
        if self.adapter_path:
            print(f"\nAdapter 로드 중: {self.adapter_path}")
            if self.device == "cpu":
                self.model = PeftModel.from_pretrained(
                    self.model,
                    self.adapter_path
                )
            else:
                self.model = PeftModel.from_pretrained(
                    self.model,
                    self.adapter_path,
                    device_map="auto"
                )
            print(f"✓ Adapter 로드 완료")

            # Adapter 로드 후 임베딩 크기 재확인
            final_vocab_size = self.model.config.vocab_size if hasattr(self.model, 'config') else self.model.base_model.config.vocab_size
            print(f"  - Adapter 로드 후 모델 vocab_size: {final_vocab_size}")

        self.model.eval()
        print(f"\n✓ 모델 초기화 완료")
        print(f"  - 최종 vocab_size: {self.model.config.vocab_size if hasattr(self.model, 'config') else self.model.base_model.config.vocab_size}")
        print(f"  - 디바이스: {self.model.device}")
        print(f"  - dtype: {self.model.dtype}")

        # GPU 메모리 사용량 출력
        if self.device == "cuda":
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            reserved = torch.cuda.memory_reserved(0) / 1024**3
            print(f"\n💾 GPU 메모리 사용량:")
            print(f"  - 할당됨: {allocated:.2f} GB")
            print(f"  - 예약됨: {reserved:.2f} GB")
            print(f"\n🎯 모델이 GPU에 로드되었습니다! 빠른 추론이 가능합니다.")

    def generate_response(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 50,
        max_new_tokens: int = 128,
        repetition_penalty: float = 1.8
    ) -> str:
        """사용자 메시지에 대한 응답 생성"""

        try:
            # 시스템 프롬프트 기본값
            if system_prompt is None:
                system_prompt = "당신은 특정 인물의 말투와 표현 방식을 학습한 AI 챗봇입니다. 학습한 인물의 말투, 어투, 표현 방식을 최대한 자연스럽게 재현하세요."

            # 간단한 프롬프트 형식 (chat template 문제 회피)
            prompt = f"{system_prompt}\n\n질문: {user_message}\n답변:"

            # 토큰화
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding=False,
                add_special_tokens=True
            )

            # 입력 검증 - vocab_size 범위 체크
            input_ids = inputs["input_ids"]
            max_token_id = input_ids.max().item()

            # PeftModel인 경우 base_model.config에서 vocab_size 가져오기
            if hasattr(self.model, 'base_model'):
                model_vocab_size = self.model.base_model.config.vocab_size
            else:
                model_vocab_size = self.model.config.vocab_size

            print(f"\n[디버그] 입력 토큰 정보:")
            print(f"  - 입력 길이: {input_ids.shape[1]}")
            print(f"  - 최대 토큰 ID: {max_token_id}")
            print(f"  - 토크나이저 vocab_size: {self.tokenizer.vocab_size}")
            print(f"  - 모델 vocab_size: {model_vocab_size}")

            if max_token_id >= model_vocab_size:
                raise ValueError(f"토큰 ID {max_token_id}가 모델 vocab_size {model_vocab_size}를 초과했습니다. 토크나이저: {self.tokenizer.vocab_size}")

            # GPU로 이동
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

            # GPU 메모리 상태 확인 (추론 시작 전)
            if self.device == "cuda":
                pre_allocated = torch.cuda.memory_allocated(0) / 1024**3
                print(f"  - GPU 메모리 사용 (추론 시작 전): {pre_allocated:.2f} GB")

            # 생성
            gen_start = time.time()
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=3,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    bos_token_id=self.tokenizer.bos_token_id,
                    use_cache=True
                )

            # 생성 시간 측정
            gen_time = time.time() - gen_start

            # 디코딩
            generated_text = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=True
            )

            # 응답 추출 (프롬프트 제거)
            # "답변:" 이후의 텍스트만 추출
            if "답변:" in generated_text:
                response = generated_text.split("답변:")[-1].strip()
            else:
                response = generated_text.strip()

            # 추론 완료 정보 출력
            tokens_generated = outputs[0].shape[0] - inputs["input_ids"].shape[1]
            print(f"\n[추론 완료]")
            print(f"  - 생성 시간: {gen_time:.2f}초")
            print(f"  - 생성 토큰 수: {tokens_generated}")
            print(f"  - 속도: {tokens_generated/gen_time:.1f} tokens/sec")
            if self.device == "cuda":
                post_allocated = torch.cuda.memory_allocated(0) / 1024**3
                print(f"  - GPU 메모리 사용: {post_allocated:.2f} GB")
                print(f"  ✓ GPU 가속 활성화됨")

            return response

        except Exception as e:
            print(f"\n[에러] 응답 생성 중 오류 발생: {str(e)}")
            print(f"[에러] 오류 타입: {type(e).__name__}")
            import traceback
            traceback.print_exc()
            raise

    def chat_loop(self):
        """대화형 인터페이스"""
        print("\n" + "=" * 60)
        print("대화를 시작합니다!")
        print("종료하려면 'quit', 'exit', 'q'를 입력하세요.")
        print("=" * 60 + "\n")

        conversation_history: List[Dict[str, str]] = []

        while True:
            try:
                # 사용자 입력
                user_input = input("You: ").strip()

                if not user_input:
                    continue

                # 종료 명령어 체크
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n대화를 종료합니다.")
                    break

                # 응답 생성
                response = self.generate_response(user_input)

                # 응답 출력
                print(f"Bot: {response}\n")

                # 대화 기록 저장
                conversation_history.append({
                    "user": user_input,
                    "bot": response
                })

            except KeyboardInterrupt:
                print("\n\n대화를 종료합니다.")
                break
            except Exception as e:
                print(f"\n오류 발생: {str(e)}\n")
                continue


def find_latest_model() -> Optional[str]:
    """가장 최근 학습된 모델 찾기"""
    models_path = Path("models")

    if not models_path.exists():
        return None

    # final_model 디렉토리 찾기
    model_dirs = []
    for run_dir in models_path.glob("memory-chatbot-*"):
        final_model = run_dir / "final_model"
        if final_model.exists():
            model_dirs.append(final_model)

    if not model_dirs:
        return None

    # 가장 최근 모델 반환
    return str(sorted(model_dirs)[-1])


def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("Memory Chatbot - Inference Mode")
    print("=" * 60)

    # 학습된 모델 찾기
    model_path = find_latest_model()

    if model_path:
        print(f"\n학습된 모델 발견: {model_path}")
        use_trained = input("학습된 모델을 사용하시겠습니까? (y/n): ").strip().lower()

        if use_trained == 'y':
            adapter_path = model_path
        else:
            adapter_path = None
    else:
        print("\n학습된 모델을 찾을 수 없습니다.")
        print("베이스 모델만 사용합니다.")
        adapter_path = None

    # Inference 초기화
    chatbot = ChatbotInference(
        base_model_name="beomi/Llama-3-Open-Ko-8B",
        adapter_path=adapter_path,
        max_length=512,
        load_in_4bit=True
    )

    # 대화 시작
    chatbot.chat_loop()


if __name__ == "__main__":
    main()
