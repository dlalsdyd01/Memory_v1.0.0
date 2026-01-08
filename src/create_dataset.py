"""
학습 데이터셋 생성 스크립트
- 전처리된 JSON 파일을 Llama-3 형식으로 변환
- Train/Validation 데이터 분할
"""

import json
import random
from pathlib import Path
from typing import List, Dict
from datetime import datetime


class DatasetCreator:
    def __init__(self, processed_data_path: str, dataset_path: str):
        self.processed_data_path = Path(processed_data_path)
        self.dataset_path = Path(dataset_path)
        self.dataset_path.mkdir(parents=True, exist_ok=True)

        # Llama-3 프롬프트 템플릿
        self.system_prompt = """당신은 특정 인물의 말투와 표현 방식을 학습한 AI 챗봇입니다.
학습한 인물의 말투, 어투, 표현 방식을 최대한 자연스럽게 재현하세요."""

    def load_processed_data(self, file_path: Path) -> Dict:
        """전처리된 JSON 데이터 로드"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def create_llama3_format(self, qa_pairs: List[Dict]) -> List[Dict]:
        """
        Llama-3 학습 형식으로 변환
        Instruction format for fine-tuning
        """
        dataset = []

        for qa in qa_pairs:
            # Llama-3 형식: <|begin_of_text|><|start_header_id|>system<|end_header_id|>...
            conversation = {
                "messages": [
                    {
                        "role": "system",
                        "content": self.system_prompt
                    },
                    {
                        "role": "user",
                        "content": qa['question']
                    },
                    {
                        "role": "assistant",
                        "content": qa['answer']
                    }
                ]
            }

            dataset.append(conversation)

        return dataset

    def split_dataset(self, dataset: List[Dict],
                     train_ratio: float = 0.9) -> tuple:
        """Train/Validation 데이터 분할"""
        random.shuffle(dataset)

        split_idx = int(len(dataset) * train_ratio)
        train_data = dataset[:split_idx]
        val_data = dataset[split_idx:]

        return train_data, val_data

    def save_dataset(self, data: List[Dict], file_path: Path):
        """JSONL 형식으로 저장"""
        with open(file_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

    def create_training_dataset(self, processed_files: List[str],
                               train_ratio: float = 0.9):
        """전체 학습 데이터셋 생성"""
        print("\n" + "=" * 60)
        print("학습 데이터셋 생성")
        print("=" * 60)

        all_qa_pairs = []
        metadata_list = []

        # 모든 전처리 파일 로드
        for file_name in processed_files:
            file_path = self.processed_data_path / file_name
            if not file_path.exists():
                print(f"⚠ 파일을 찾을 수 없습니다: {file_path}")
                continue

            print(f"\n처리 중: {file_name}")
            data = self.load_processed_data(file_path)

            qa_pairs = data['qa_pairs']
            all_qa_pairs.extend(qa_pairs)

            metadata_list.append({
                'file': file_name,
                'qa_count': len(qa_pairs),
                'style_analysis': data['metadata'].get('style_analysis', {})
            })

            print(f"✓ {len(qa_pairs)}개 Q&A 쌍 로드")

        print(f"\n총 {len(all_qa_pairs)}개 Q&A 쌍 수집 완료")

        # 데이터 품질 체크
        print("\n데이터 품질 체크...")
        filtered_qa_pairs = self._filter_quality(all_qa_pairs)
        print(f"✓ {len(filtered_qa_pairs)}개 유효한 데이터")

        # Llama-3 형식으로 변환
        print("\nLlama-3 형식으로 변환 중...")
        dataset = self.create_llama3_format(filtered_qa_pairs)
        print(f"✓ {len(dataset)}개 대화 변환 완료")

        # Train/Validation 분할
        print(f"\nTrain/Validation 분할 ({train_ratio:.0%}/{(1-train_ratio):.0%})...")
        train_data, val_data = self.split_dataset(dataset, train_ratio)
        print(f"✓ Train: {len(train_data)}개")
        print(f"✓ Validation: {len(val_data)}개")

        # 저장
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        train_file = self.dataset_path / f"train_{timestamp}.jsonl"
        val_file = self.dataset_path / f"val_{timestamp}.jsonl"
        metadata_file = self.dataset_path / f"metadata_{timestamp}.json"

        print("\n저장 중...")
        self.save_dataset(train_data, train_file)
        self.save_dataset(val_data, val_file)

        # 메타데이터 저장
        metadata = {
            'created_at': timestamp,
            'total_qa_pairs': len(all_qa_pairs),
            'filtered_qa_pairs': len(filtered_qa_pairs),
            'train_size': len(train_data),
            'val_size': len(val_data),
            'train_ratio': train_ratio,
            'files_processed': metadata_list
        }

        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        print(f"✓ Train 데이터: {train_file}")
        print(f"✓ Validation 데이터: {val_file}")
        print(f"✓ 메타데이터: {metadata_file}")

        print("\n" + "=" * 60)
        print("데이터셋 생성 완료!")
        print("=" * 60)

        return {
            'train_file': str(train_file),
            'val_file': str(val_file),
            'metadata_file': str(metadata_file),
            'stats': metadata
        }

    def _filter_quality(self, qa_pairs: List[Dict]) -> List[Dict]:
        """데이터 품질 필터링"""
        filtered = []

        for qa in qa_pairs:
            question = qa['question'].strip()
            answer = qa['answer'].strip()

            # 기본 체크
            if not question or not answer:
                continue

            # 너무 짧은 답변 제외 (2글자 이하)
            if len(answer) < 2:
                continue

            # 너무 긴 답변 제외 (500자 이상)
            if len(answer) > 500:
                continue

            # 질문과 답변이 동일한 경우 제외
            if question == answer:
                continue

            filtered.append(qa)

        return filtered

    def create_sample_data(self, output_file: str, num_samples: int = 5):
        """샘플 데이터 생성 (테스트용)"""
        sample_qa_pairs = [
            {"question": "오늘 뭐해?", "answer": "집에서 쉬고 있어~ 너는?"},
            {"question": "밥 먹었어?", "answer": "응 먹었어! 치킨 먹었는데 맛있었어ㅎㅎ"},
            {"question": "주말에 시간 돼?", "answer": "주말? 토요일은 괜찮은데 일요일은 약속 있어"},
            {"question": "피곤해 보여", "answer": "맞아ㅠㅠ 요즘 일이 너무 많아서 힘들어"},
            {"question": "고마워!", "answer": "천만에~ 언제든지 말해!"},
        ]

        dataset = self.create_llama3_format(sample_qa_pairs[:num_samples])

        output_path = self.dataset_path / output_file
        self.save_dataset(dataset, output_path)

        print(f"샘플 데이터 생성 완료: {output_path}")
        return str(output_path)


def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("학습 데이터셋 생성")
    print("=" * 60)

    processed_data_path = "data/processed"
    dataset_path = "data/dataset"

    creator = DatasetCreator(processed_data_path, dataset_path)

    # 전처리된 파일 목록 확인
    processed_files = list(Path(processed_data_path).glob("processed_*.json"))

    if not processed_files:
        print("\n⚠ 전처리된 파일이 없습니다.")
        print("먼저 preprocessing.py를 실행하여 데이터를 전처리하세요.")

        # 테스트용 샘플 데이터 생성
        print("\n테스트용 샘플 데이터를 생성할까요? (y/n)")
        response = input().strip().lower()

        if response == 'y':
            creator.create_sample_data("sample_train.jsonl")
        return

    print(f"\n발견된 전처리 파일 ({len(processed_files)}개):")
    for i, file_path in enumerate(processed_files, 1):
        print(f"  {i}. {file_path.name}")

    # 사용자 확인
    print("\n위 파일들로 학습 데이터셋을 생성하시겠습니까? (y/n)")
    response = input().strip().lower()

    if response != 'y':
        print("취소되었습니다.")
        return

    # Train/Validation 비율 입력
    print("\nTrain 데이터 비율을 입력하세요 (기본값: 0.9): ")
    train_ratio_input = input().strip()

    try:
        train_ratio = float(train_ratio_input) if train_ratio_input else 0.9
        if not 0 < train_ratio < 1:
            raise ValueError
    except ValueError:
        print("잘못된 입력입니다. 기본값 0.9를 사용합니다.")
        train_ratio = 0.9

    # 데이터셋 생성
    file_names = [f.name for f in processed_files]
    result = creator.create_training_dataset(file_names, train_ratio)

    print("\n생성된 파일:")
    print(f"  Train: {result['train_file']}")
    print(f"  Validation: {result['val_file']}")
    print(f"  Metadata: {result['metadata_file']}")

    print(f"\n통계:")
    print(f"  총 Q&A 쌍: {result['stats']['total_qa_pairs']}")
    print(f"  유효 데이터: {result['stats']['filtered_qa_pairs']}")
    print(f"  Train 크기: {result['stats']['train_size']}")
    print(f"  Validation 크기: {result['stats']['val_size']}")


if __name__ == "__main__":
    main()
