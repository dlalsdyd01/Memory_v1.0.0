"""
GPU 상태 확인 스크립트
"""

import torch

print("=" * 60)
print("GPU 상태 확인")
print("=" * 60)

# CUDA 사용 가능 여부
print(f"\n1. CUDA 사용 가능: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    # GPU 정보
    print(f"2. GPU 개수: {torch.cuda.device_count()}")
    print(f"3. 현재 GPU: {torch.cuda.current_device()}")
    print(f"4. GPU 이름: {torch.cuda.get_device_name(0)}")

    # GPU 메모리
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    allocated_memory = torch.cuda.memory_allocated(0) / 1024**3
    reserved_memory = torch.cuda.memory_reserved(0) / 1024**3
    free_memory = total_memory - reserved_memory

    print(f"\n5. GPU 메모리 정보:")
    print(f"   - 전체: {total_memory:.2f} GB")
    print(f"   - 할당됨: {allocated_memory:.2f} GB")
    print(f"   - 예약됨: {reserved_memory:.2f} GB")
    print(f"   - 사용 가능: {free_memory:.2f} GB")

    # CUDA 버전
    print(f"\n6. CUDA 버전: {torch.version.cuda}")
    print(f"7. cuDNN 버전: {torch.backends.cudnn.version()}")

    # 간단한 GPU 테스트
    print(f"\n8. GPU 연산 테스트...")
    try:
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print(f"   ✓ GPU 연산 성공!")
        print(f"   - Tensor device: {z.device}")
    except Exception as e:
        print(f"   ✗ GPU 연산 실패: {str(e)}")
else:
    print("\n⚠ CUDA를 사용할 수 없습니다.")
    print("   - GPU 드라이버가 설치되어 있는지 확인하세요.")
    print("   - PyTorch가 CUDA 버전으로 설치되어 있는지 확인하세요.")

print("\n" + "=" * 60)
