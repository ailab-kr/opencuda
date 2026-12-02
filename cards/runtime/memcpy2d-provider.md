---
id: runtime-memcpy2d-provider
kind: component
name: One-command 2D device-to-device copies (cudaMemcpy2D / cudaMemcpy2DAsync)
spec_sources:
  - public CUDA Runtime API documentation (cudaMemcpy2D, cudaMemcpy2DAsync, Memory Management)
  - Khronos OpenCL 3.0 API and C specifications (clEnqueueNDRangeKernel, SVM pointers as kernel arguments)
  - backends/interface/ocu_copy_provider.h (this card's interface)
backend_map:
  cpu: runtime/ over backends/cpu/ (row loop, no provider)
  opencl: runtime/ over backends/opencl/ (provider, one kernel)
state: gpu-pass (Intel Arc Pro B70, compute-runtime 26.35)
owner_spec: AI Lab 2026-12-03
owner_tests: AI Lab 2026-12-03
owner_impl: AI Lab 2026-12-03
cost: { hours: 1.5, ai_usage: 1 }
---

## 동작

`cudaMemcpy2D`·`cudaMemcpy2DAsync`는 `height`줄의 `width`바이트를 복사한다(원본 줄 간격 `spitch`, 대상 줄 간격 `dpitch`). 지금까지 실행 API는 줄마다 `mem_copy`를 한 번씩 불렀다. 장치 간 복사에서 줄이 많으면 명령이 줄 수만큼 생긴다.

- 근거(2026-12-02, Intel Arc Pro B70): llama.cpp CUDA 백엔드는 같은 형식의 비연속 텐서 복사를 `cudaMemcpy2DAsync`로 한다(`ggml_cuda_cpy_as_memcpy_2d`). Inkling-2-Mini 생성 64토큰에 장치 간 복사 명령 17,979,616개(토큰당 약 28만, 명령당 0.6 µs, 명령 사이 빈 시간 합 39초), 생성 1.3 토큰/초.
- 바꾼 동작: 백엔드가 `get_provider("copy")`로 `ocu_copy_provider`(판 1)를 내놓으면, 장치 간 2D 복사는 그 `copy_2d` 한 번으로 한다. 내놓지 않으면 지금처럼 줄마다 복사한다.
- `width == spitch == dpitch`이면(빈틈 없는 연속 영역) 백엔드와 무관하게 `mem_copy` 한 번으로 한다.
- OpenCL 백엔드: 장치마다 한 번 만드는 작은 OpenCL C 커널 하나로 모든 줄을 복사한다. 포인터·줄 간격·너비가 16바이트 경계면 16바이트 단위, 4바이트 경계면 4바이트 단위, 아니면 1바이트 단위.
- 호스트가 낀 2D 복사(H2D, D2H)는 바꾸지 않는다(페이지 고정 여부에 따른 완료 시점 규칙이 있다).

## 경계 조건

- `width > spitch` 또는 `width > dpitch`면 `cudaErrorInvalidValue`(문서). `width == 0` 또는 `height == 0`이면 아무것도 하지 않고 성공.
- 원본·대상이 닿는 범위(`(height-1)·pitch + width`)가 할당 밖이면 `cudaErrorInvalidValue`(줄 단위 복사와 같은 결과, 아무것도 쓰지 않음).
- 원본과 대상이 겹치면 결과는 정하지 않는다(CUDA 문서와 같음).
- 비동기 호출은 스트림 순서를 지킨다: 앞선 커널의 결과를 읽고, 뒤의 커널이 결과를 본다.
- 결함 차단(장애 표시가 있는 장치)은 `mem_copy`와 같이 거절한다.

## 검증할 것

1. 장치 간 2D 복사가 바이트 단위로 정확하다: 너비 1·3·4·16·17·64·256바이트, 줄 간격 = 너비와 > 너비, 원본·대상 시작 주소가 1·4·16바이트 어긋난 경우, 줄 수 1·2·1000·100,000. 줄 사이 빈틈(대상의 `dpitch - width`)은 그대로 남는다.
2. `cudaMemcpy2DAsync`가 스트림 순서를 지킨다: 커널이 원본을 쓰고 → 2D 복사 → 커널이 대상을 읽어 다시 쓰고 → 호스트로 가져와 확인.
3. `cudaMemcpyDefault`로 부른 장치 간 2D 복사도 같은 결과.
4. 오류: `width > spitch`, `width > dpitch`는 `cudaErrorInvalidValue`, 범위 밖 대상·원본도 `cudaErrorInvalidValue`이고 대상 메모리는 그대로.
5. H2D·D2H 2D 복사는 전과 같이 동작(회귀 없음).
6. (B70, 성능) 줄 100,000개 × 16바이트 장치 간 복사가 줄 단위 방식보다 100배 이상 빠르고, llama.cpp Inkling-2-Mini 생성에서 `[memcpy D2D]` 명령 수가 토큰당 수백 개 이하로 준다.

## 결과 (2026-12-03)

- `tests/runtime/rt_memcpy2d.cu`: CPU 경로 42/42(줄 단위 경로), B70 SPIR-V 경로 42/42(제공자 경로). CPU 경로 실행 API 시험 93/93.
- 속도(같은 시험의 10회 복사, 줄 100,000개 × 16바이트): B70 0.63 ms, CPU 경로(줄 단위) 591 ms.
- llama.cpp 559afe3(CUDA 백엔드, `OCU_COMPUTE_CAPABILITY=7.0`, `-fa 0`), B70, llama-bench pp512 / tg128(토큰/초), 고치기 전 → 후: Inkling-2-Mini Q4_K_M 506 / 1.3 → 486 / 46.1(같은 장비 llama.cpp SYCL 414 / 47.1), Qwen3.6-35B-A3B UD-IQ3_S 1882 / 80.5 → 1894 / 80.6, Qwen3-0.6B Q8_0 14766 / 264 → 14959 / 288.
- test-backend-ops(CUDA0, cc 7.0): CPY 286, DUP 10, CONT 91, SET_ROWS 211, GET_ROWS 239, CONCAT 252 모두 통과. 고친 직후 첫 실행에서 CONT·SET_ROWS·GET_ROWS·CONCAT이 한 번씩 호스트 세그멘테이션 오류로 끝났고, 다시 돌린 11번은 모두 통과했다(GPU 오류 덤프 없음). 원인 미확인, 관찰 중.
