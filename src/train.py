"""
Llama-3-Korean 8B 모델 학습 스크립트
QLoRA를 사용한 효율적인 파인튜닝 (RTX 3050 4GB 최적화)
"""

import os
import json
import torch
from pathlib import Path
from typing import Optional
from datetime import datetime

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from datasets import load_dataset


class LlamaChatbotTrainer:
    def __init__(
        self,
        model_name: str = "beomi/Llama-3-Open-Ko-8B",
        output_dir: str = "models",
        max_length: int = 512
    ):
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.max_length = max_length
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Llama-3 Korean Chatbot Trainer")
        print(f"{'='*60}")
        print(f"모델: {model_name}")
        print(f"출력 디렉토리: {output_dir}")
        print(f"최대 길이: {max_length}")

        # GPU 확인
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"디바이스: {self.device}")

        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"GPU: {gpu_name}")
            print(f"VRAM: {gpu_memory:.1f} GB")

    def load_model_and_tokenizer(self):
        """4-bit 양자화된 모델과 토크나이저 로드"""
        print("\n모델과 토크나이저 로드 중...")

        # 4-bit 양자화 설정 (RTX 3050 최적화)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        # 토크나이저 로드
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )

        # 패딩 토큰 설정
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        print(f"✓ 토크나이저 로드 완료")

        # 모델 로드
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16
        )

        print(f"✓ 모델 로드 완료 (4-bit 양자화)")

        # Gradient checkpointing 활성화
        self.model.gradient_checkpointing_enable()

        # K-bit 학습 준비
        self.model = prepare_model_for_kbit_training(self.model)

        print(f"✓ 모델 학습 준비 완료")

    def setup_lora(self, lora_r: int = 16, lora_alpha: int = 32,
                   lora_dropout: float = 0.05):
        """LoRA 설정"""
        print("\nLoRA 설정 중...")

        # LoRA 설정
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj"
            ],
            lora_dropout=lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )

        # LoRA 적용
        self.model = get_peft_model(self.model, lora_config)

        # 학습 가능한 파라미터 출력
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_percent = 100 * trainable_params / total_params

        print(f"✓ LoRA 적용 완료")
        print(f"  - Rank (r): {lora_r}")
        print(f"  - Alpha: {lora_alpha}")
        print(f"  - Dropout: {lora_dropout}")
        print(f"  - 학습 가능 파라미터: {trainable_params:,} / {total_params:,}")
        print(f"  - 학습 비율: {trainable_percent:.2f}%")

    def load_dataset_from_jsonl(self, train_file: str, val_file: Optional[str] = None):
        """JSONL 데이터셋 로드"""
        print("\n데이터셋 로드 중...")

        # 데이터셋 로드
        data_files = {"train": train_file}
        if val_file:
            data_files["validation"] = val_file

        dataset = load_dataset("json", data_files=data_files)

        print(f"✓ Train 데이터: {len(dataset['train'])}개")
        if val_file:
            print(f"✓ Validation 데이터: {len(dataset['validation'])}개")

        return dataset

    def preprocess_function(self, examples):
        """데이터 전처리 함수"""
        texts = []

        for messages in examples["messages"]:
            # Llama-3 chat template 적용
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(text)

        # 토큰화
        model_inputs = self.tokenizer(
            texts,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        # labels 설정 (input_ids와 동일)
        model_inputs["labels"] = model_inputs["input_ids"].clone()

        return model_inputs

    def train(
        self,
        train_file: str,
        val_file: Optional[str] = None,
        num_epochs: int = 3,
        batch_size: int = 1,
        gradient_accumulation_steps: int = 8,
        learning_rate: float = 2e-4,
        warmup_steps: int = 100,
        logging_steps: int = 10,
        save_steps: int = 100,
        eval_steps: int = 100
    ):
        """모델 학습"""
        print("\n" + "=" * 60)
        print("학습 시작")
        print("=" * 60)

        # 데이터셋 로드
        dataset = self.load_dataset_from_jsonl(train_file, val_file)

        # 데이터 전처리
        print("\n데이터 전처리 중...")
        tokenized_dataset = dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=dataset["train"].column_names,
            desc="토큰화 중"
        )
        print("✓ 전처리 완료")

        # 학습 설정
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"memory-chatbot-{timestamp}"
        output_path = self.output_dir / run_name

        # Validation 데이터 유무에 따라 다른 설정
        training_args_dict = {
            "output_dir": str(output_path),
            "num_train_epochs": num_epochs,
            "per_device_train_batch_size": batch_size,
            "per_device_eval_batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "learning_rate": learning_rate,
            "warmup_steps": warmup_steps,
            "logging_steps": logging_steps,
            "save_steps": save_steps,
            "save_total_limit": 3,
            "fp16": True,
            "optim": "paged_adamw_8bit",
            "lr_scheduler_type": "cosine",
            "report_to": "none",
            "save_safetensors": True,
            "gradient_checkpointing": True,
        }

        # Validation 데이터가 있을 때만 evaluation 관련 설정 추가
        if val_file:
            training_args_dict.update({
                "eval_steps": eval_steps,
                "eval_strategy": "steps",  # evaluation_strategy -> eval_strategy
                "load_best_model_at_end": True,
                "metric_for_best_model": "eval_loss",
                "greater_is_better": False,
            })

        training_args = TrainingArguments(**training_args_dict)

        # Data Collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )

        # Trainer 초기화
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset.get("validation"),
            data_collator=data_collator,
        )

        # 학습 설정 출력
        print("\n학습 설정:")
        print(f"  - Epochs: {num_epochs}")
        print(f"  - Batch size: {batch_size}")
        print(f"  - Gradient accumulation: {gradient_accumulation_steps}")
        print(f"  - Effective batch size: {batch_size * gradient_accumulation_steps}")
        print(f"  - Learning rate: {learning_rate}")
        print(f"  - Warmup steps: {warmup_steps}")
        print(f"  - 출력 디렉토리: {output_path}")

        # 학습 시작
        print("\n학습 시작...")
        print("-" * 60)

        trainer.train()

        print("\n" + "=" * 60)
        print("학습 완료!")
        print("=" * 60)

        # 모델 저장
        print("\n모델 저장 중...")
        final_model_path = output_path / "final_model"
        trainer.save_model(str(final_model_path))
        self.tokenizer.save_pretrained(str(final_model_path))

        print(f"✓ 최종 모델 저장: {final_model_path}")

        # 학습 정보 저장
        training_info = {
            "model_name": self.model_name,
            "timestamp": timestamp,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "learning_rate": learning_rate,
            "train_samples": len(tokenized_dataset["train"]),
            "val_samples": len(tokenized_dataset["validation"]) if val_file else 0,
            "output_path": str(final_model_path)
        }

        info_file = output_path / "training_info.json"
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(training_info, f, ensure_ascii=False, indent=2)

        print(f"✓ 학습 정보 저장: {info_file}")

        return str(final_model_path)


def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("Memory Chatbot Training")
    print("=" * 60)

    # 데이터셋 파일 찾기
    dataset_path = Path("data/dataset")
    train_files = list(dataset_path.glob("train_*.jsonl"))
    val_files = list(dataset_path.glob("val_*.jsonl"))

    if not train_files:
        print("\n⚠ 학습 데이터를 찾을 수 없습니다.")
        print("먼저 create_dataset.py를 실행하여 데이터셋을 생성하세요.")
        return

    # 가장 최근 파일 선택
    train_file = sorted(train_files)[-1]
    val_file = sorted(val_files)[-1] if val_files else None

    print(f"\n학습 데이터: {train_file.name}")
    if val_file:
        print(f"검증 데이터: {val_file.name}")

    # Trainer 초기화
    trainer = LlamaChatbotTrainer(
        model_name="beomi/Llama-3-Open-Ko-8B",
        output_dir="models",
        max_length=512
    )

    # 모델과 토크나이저 로드
    trainer.load_model_and_tokenizer()

    # LoRA 설정
    trainer.setup_lora(
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05
    )

    # 학습 시작
    final_model_path = trainer.train(
        train_file=str(train_file),
        val_file=str(val_file) if val_file else None,
        num_epochs=3,
        batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        warmup_steps=100,
        logging_steps=10,
        save_steps=100,
        eval_steps=100
    )

    print(f"\n최종 모델 경로: {final_model_path}")
    print("\n다음 단계:")
    print("  1. 추론 테스트: python src/inference.py")
    print("  2. 서버 실행: python src/server.py")


if __name__ == "__main__":
    main()
