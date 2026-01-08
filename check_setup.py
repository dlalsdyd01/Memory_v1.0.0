"""
프로젝트 설정 검증 스크립트
"""

import sys
from pathlib import Path


def check_directory_structure():
    """디렉토리 구조 확인"""
    print("\n[1] 디렉토리 구조 확인")
    print("-" * 60)

    required_dirs = [
        "data/raw",
        "data/processed",
        "data/dataset",
        "src",
        "models",
        "web",
        "notebooks"
    ]

    all_exist = True
    for dir_path in required_dirs:
        path = Path(dir_path)
        exists = path.exists()
        status = "✓" if exists else "✗"
        print(f"{status} {dir_path}")

        if not exists:
            all_exist = False

    return all_exist


def check_files():
    """필수 파일 확인"""
    print("\n[2] 필수 파일 확인")
    print("-" * 60)

    required_files = [
        "requirements.txt",
        "environment.yml",
        "setup.bat",
        "README.md",
        "QUICKSTART.md",
        "config.json",
        "src/preprocessing.py",
        "src/create_dataset.py",
        "src/train.py",
        "src/inference.py",
        "src/server.py",
        "web/index.html"
    ]

    all_exist = True
    for file_path in required_files:
        path = Path(file_path)
        exists = path.exists()
        status = "✓" if exists else "✗"
        print(f"{status} {file_path}")

        if not exists:
            all_exist = False

    return all_exist


def check_python_packages():
    """Python 패키지 확인"""
    print("\n[3] Python 패키지 확인")
    print("-" * 60)

    required_packages = {
        "torch": "PyTorch",
        "transformers": "Transformers",
        "peft": "PEFT",
        "bitsandbytes": "BitsAndBytes",
        "fastapi": "FastAPI",
        "uvicorn": "Uvicorn",
        "datasets": "Datasets"
    }

    all_installed = True
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {name}")
        except ImportError:
            print(f"✗ {name} - Not installed")
            all_installed = False

    return all_installed


def check_gpu():
    """GPU 확인"""
    print("\n[4] GPU 확인")
    print("-" * 60)

    try:
        import torch

        if torch.cuda.is_available():
            print(f"✓ GPU 사용 가능")
            print(f"  - GPU: {torch.cuda.get_device_name(0)}")
            print(f"  - CUDA 버전: {torch.version.cuda}")
            print(f"  - VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            return True
        else:
            print("✗ GPU를 사용할 수 없습니다")
            print("  CPU로 실행 가능하지만 매우 느립니다")
            return False
    except Exception as e:
        print(f"✗ GPU 확인 중 오류: {str(e)}")
        return False


def check_sample_data():
    """샘플 데이터 확인"""
    print("\n[5] 샘플 데이터 확인")
    print("-" * 60)

    sample_file = Path("data/raw/sample_chat.txt")
    if sample_file.exists():
        print(f"✓ 샘플 데이터 있음: {sample_file}")
        return True
    else:
        print(f"✗ 샘플 데이터 없음")
        return False


def main():
    """메인 실행 함수"""
    print("=" * 60)
    print("Memory Chatbot - 설정 검증")
    print("=" * 60)

    results = {
        "디렉토리 구조": check_directory_structure(),
        "필수 파일": check_files(),
        "Python 패키지": check_python_packages(),
        "GPU": check_gpu(),
        "샘플 데이터": check_sample_data()
    }

    print("\n" + "=" * 60)
    print("검증 결과")
    print("=" * 60)

    for name, result in results.items():
        status = "✓ 통과" if result else "✗ 실패"
        print(f"{name}: {status}")

    all_passed = all(results.values())

    print("\n" + "=" * 60)
    if all_passed:
        print("✓ 모든 검증 통과!")
        print("\n다음 단계:")
        print("  1. 카카오톡 대화 파일을 data/raw/에 넣기")
        print("  2. python src/preprocessing.py 실행")
        print("  3. python src/create_dataset.py 실행")
        print("  4. python src/train.py 실행")
        print("  5. python src/server.py 실행")
    else:
        print("✗ 일부 검증 실패")
        print("\n해결 방법:")
        if not results["Python 패키지"]:
            print("  - pip install -r requirements.txt 실행")
        if not results["GPU"]:
            print("  - NVIDIA 드라이버 및 CUDA 설치 확인")
            print("  - PyTorch CUDA 버전 재설치")

    print("=" * 60)


if __name__ == "__main__":
    main()
