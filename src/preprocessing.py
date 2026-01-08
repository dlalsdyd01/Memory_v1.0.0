"""
카카오톡 대화 데이터 전처리 스크립트
- txt 파일에서 대화 내용 추출
- 이모티콘, 사진, 동영상 등 메타데이터 제거
- 개인정보 비식별화 처리
"""

import re
import json
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime


class KakaoTalkPreprocessor:
    def __init__(self, raw_data_path: str, processed_data_path: str):
        self.raw_data_path = Path(raw_data_path)
        self.processed_data_path = Path(processed_data_path)
        self.processed_data_path.mkdir(parents=True, exist_ok=True)

        # 제거할 패턴들
        self.patterns_to_remove = [
            r'이모티콘',
            r'사진',
            r'동영상',
            r'음성메시지',
            r'파일',
            r'deleted message',
            r'삭제된 메시지입니다',
        ]

    def read_kakaotalk_txt(self, file_path: Path) -> str:
        """카카오톡 txt 파일 읽기 (인코딩 처리)"""
        encodings = ['utf-8', 'cp949', 'euc-kr']

        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue

        raise ValueError(f"파일을 읽을 수 없습니다: {file_path}")

    def parse_messages(self, content: str) -> List[Dict[str, str]]:
        """대화 내용 파싱"""
        messages = []

        # 날짜 구분선 제거
        lines = content.split('\n')

        current_message = None

        for line in lines:
            line = line.strip()

            # 빈 줄, 날짜 구분선, 헤더 건너뛰기
            if not line or line.startswith('-' * 10):
                continue

            # 카카오톡 헤더 건너뛰기
            if '님과 카카오톡 대화' in line or line.startswith('저장한 날짜'):
                continue

            # 메시지 형식: "[이름] [시간] 내용" (카카오톡 최신 형식)
            # 또는 "이름 : 내용" (구 형식)
            # 먼저 새 형식 시도
            match = re.match(r'^\[(.+?)\]\s*\[.+?\]\s*(.+)$', line)

            # 새 형식이 아니면 구 형식 시도
            if not match:
                match = re.match(r'^(.+?)\s*:\s*(.+)$', line)

            if match:
                speaker = match.group(1).strip()
                message = match.group(2).strip()

                # 제거할 패턴 체크
                if any(re.search(pattern, message, re.IGNORECASE)
                       for pattern in self.patterns_to_remove):
                    continue

                # 빈 메시지 건너뛰기
                if not message:
                    continue

                current_message = {
                    'speaker': speaker,
                    'message': message,
                    'timestamp': datetime.now().isoformat()  # 실제로는 파일에서 추출
                }
                messages.append(current_message)
            elif current_message:
                # 이전 메시지의 연속 (멀티라인 메시지)
                current_message['message'] += ' ' + line

        return messages

    def create_qa_pairs(self, messages: List[Dict[str, str]],
                       target_speaker: str) -> List[Dict[str, str]]:
        """
        [상대방:질문] → [나:답변] 형식의 Q&A 쌍 생성
        target_speaker: 학습할 대상 인물의 이름
        """
        qa_pairs = []

        for i in range(len(messages) - 1):
            current = messages[i]
            next_msg = messages[i + 1]

            # 상대방이 말하고 타겟이 답변한 경우
            if current['speaker'] != target_speaker and next_msg['speaker'] == target_speaker:
                qa_pairs.append({
                    'question': current['message'],
                    'answer': next_msg['message'],
                    'questioner': current['speaker'],
                    'answerer': next_msg['speaker']
                })

        return qa_pairs

    def anonymize_personal_info(self, text: str) -> str:
        """개인정보 비식별화"""
        # 전화번호 패턴
        text = re.sub(r'\d{2,3}-\d{3,4}-\d{4}', '[전화번호]', text)

        # 이메일 패턴
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
                     '[이메일]', text)

        # 주민등록번호 패턴
        text = re.sub(r'\d{6}-\d{7}', '[주민번호]', text)

        # 카드번호 패턴
        text = re.sub(r'\d{4}-\d{4}-\d{4}-\d{4}', '[카드번호]', text)

        return text

    def analyze_style(self, messages: List[Dict[str, str]],
                     target_speaker: str) -> Dict:
        """말투 특성 분석"""
        target_messages = [m['message'] for m in messages
                          if m['speaker'] == target_speaker]

        if not target_messages:
            return {}

        total_chars = sum(len(msg) for msg in target_messages)
        avg_length = total_chars / len(target_messages)

        # 이모티콘 사용 패턴
        emoji_pattern = re.compile(
            "[\U0001F600-\U0001F64F"  # 이모티콘
            "\U0001F300-\U0001F5FF"  # 기호
            "\U0001F680-\U0001F6FF"  # 교통
            "\U0001F1E0-\U0001F1FF"  # 국기
            "]+", flags=re.UNICODE
        )
        emoji_count = sum(len(emoji_pattern.findall(msg)) for msg in target_messages)

        # 문장 종결 패턴
        ending_patterns = {
            '~': sum(msg.count('~') for msg in target_messages),
            '!': sum(msg.count('!') for msg in target_messages),
            '?': sum(msg.count('?') for msg in target_messages),
            'ㅋ': sum(msg.count('ㅋ') for msg in target_messages),
            'ㅎ': sum(msg.count('ㅎ') for msg in target_messages),
        }

        return {
            'total_messages': len(target_messages),
            'avg_message_length': round(avg_length, 2),
            'emoji_usage': emoji_count,
            'ending_patterns': ending_patterns
        }

    def process_file(self, file_name: str, target_speaker: str) -> Tuple[str, Dict]:
        """전체 프로세스 실행"""
        print(f"\n처리 중: {file_name}")

        # 1. 파일 읽기
        file_path = self.raw_data_path / file_name
        content = self.read_kakaotalk_txt(file_path)
        print(f"✓ 파일 읽기 완료")

        # 2. 메시지 파싱
        messages = self.parse_messages(content)
        print(f"✓ {len(messages)}개 메시지 파싱 완료")

        # 3. Q&A 쌍 생성
        qa_pairs = self.create_qa_pairs(messages, target_speaker)
        print(f"✓ {len(qa_pairs)}개 Q&A 쌍 생성 완료")

        # 4. 개인정보 비식별화
        for qa in qa_pairs:
            qa['question'] = self.anonymize_personal_info(qa['question'])
            qa['answer'] = self.anonymize_personal_info(qa['answer'])
        print(f"✓ 개인정보 비식별화 완료")

        # 5. 말투 분석
        style_analysis = self.analyze_style(messages, target_speaker)
        print(f"✓ 말투 분석 완료")

        # 6. 결과 저장
        output_file = self.processed_data_path / f"processed_{file_name.replace('.txt', '.json')}"

        result = {
            'metadata': {
                'source_file': file_name,
                'target_speaker': target_speaker,
                'processed_date': datetime.now().isoformat(),
                'style_analysis': style_analysis
            },
            'qa_pairs': qa_pairs
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"✓ 저장 완료: {output_file}")

        return str(output_file), style_analysis


def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("카카오톡 대화 데이터 전처리")
    print("=" * 60)

    # 경로 설정
    raw_data_path = "data/raw"
    processed_data_path = "data/processed"

    preprocessor = KakaoTalkPreprocessor(raw_data_path, processed_data_path)

    # 처리할 파일 입력
    print("\n처리할 카카오톡 대화 파일을 data/raw/ 폴더에 넣어주세요.")
    print("파일 이름 예시: kakaotalk_chat.txt")

    file_name = input("\n파일 이름을 입력하세요: ").strip()

    if not file_name:
        print("파일 이름이 입력되지 않았습니다.")
        return

    # 학습 대상 인물 입력
    target_speaker = input("학습할 대상 인물의 이름을 입력하세요: ").strip()

    if not target_speaker:
        print("대상 인물의 이름이 입력되지 않았습니다.")
        return

    try:
        # 처리 실행
        output_file, style_analysis = preprocessor.process_file(file_name, target_speaker)

        print("\n" + "=" * 60)
        print("처리 완료!")
        print("=" * 60)
        print(f"\n출력 파일: {output_file}")
        print(f"\n말투 분석 결과:")
        print(f"  - 총 메시지 수: {style_analysis.get('total_messages', 0)}")
        print(f"  - 평균 메시지 길이: {style_analysis.get('avg_message_length', 0)}자")
        print(f"  - 이모지 사용: {style_analysis.get('emoji_usage', 0)}회")

    except FileNotFoundError:
        print(f"\n오류: {file_name} 파일을 찾을 수 없습니다.")
        print(f"파일을 {raw_data_path}/ 폴더에 넣어주세요.")
    except Exception as e:
        print(f"\n오류 발생: {str(e)}")


if __name__ == "__main__":
    main()
