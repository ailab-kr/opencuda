# Intel Arc Pro B70 최종 보고 (2026-11-25 .. 2026-12-03)

[English](arc-pro-b70-final.md) · **한국어** · 상세: [결과](arc-pro-b70.ko.md),
[2026-11-28 기록](arc-pro-b70-log-2026-11-28.ko.md), [사고 기록](arc-pro-b70-incidents.ko.md),
[2026-12-03 실험](experiments/2026-12-03/README.md)

평가 장비(Arc Pro B70 32 GB 1장, 다른 작업과 공유)는 2026-12-03에 반납한다. OpenGPU가 이 장비에서 도달한 지점,
방법, 얻은 노하우를 모아 다른 Xe2 GPU에서 이어갈 수 있게 정리한다.

## 최종 위치

llama.cpp **CUDA 백엔드**(아래 작은 패치 외 무수정)를 OpenGPU로 SPIR-V/OpenCL용으로 빌드해, 같은 GPU에서 llama.cpp
SYCL 백엔드와 비교했다(llama-bench, t/s).

입력 처리(따로 적지 않으면 FlashAttention 켬):

| 모델 | 프롬프트 | OpenGPU | SYCL | 비율 |
|---|---|---|---|---|
| Qwen3.8-27B UD-Q4_K_M(dense) | 512 / 4096 | **930 / 900** | 778 / 780 | **1.20배 / 1.15배** |
| Qwen3.6-35B-A3B UD-Q4_K_XL(MoE) | 512 / 4096 | 3275 / 3104 | 3236 / 3224 | 1.01배 / 0.96배 |
| Qwen3.6-35B-A3B UD-IQ3_S(MoE), FA 끔 | 512 | 2685-2730 | 2394 | 1.12-1.14배 |
| Inkling-2-Mini Q4_K_M(MoE) | 512 | 1182 | 414 | 2.9배 |
| Llama-3.2-1B Q4_K_M | 512 / 4096 | 19456 / 17908 | 20977 / 18999 | 0.93배 / 0.94배 |
| Gemma-3-1B Q4_K_M | 512 / 4096 | 14831 / 15329 | 15363 / 16619 | 0.97배 / 0.92배 |

생성(tg128, FA 켬):

| 모델 | OpenGPU | SYCL | 비율 |
|---|---|---|---|
| Qwen3.6-35B-A3B UD-IQ3_S | 108-109 | 97.3 | **1.12배** |
| Inkling-2-Mini Q4_K_M | 54.7-56.1 | 46.9 | **1.17배** |
| Gemma-3-1B Q4_K_M | 252 | 149 | **1.7배** |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 105.8 | 106.0 | 1.00배 |
| Qwen3.8-27B UD-Q4_K_M | 24.5 | 24.6 | 1.00배 |
| Llama-3.2-1B Q4_K_M | 410.5 | 435.9 | 0.94배 |
| Qwen3-0.6B Q8_0 | 307 | 399 | 0.77배(실행 비용) |

8192 토큰 문맥에서도 비율은 같다(27B 19.7 대 20.7, Qwen3.6 89.6 대 91.6, Llama-3.2-1B 272 대 249).

정확성: 테스트가 있는 llama.cpp 연산 전부 통과(MUL_MAT 2815/2815, MUL_MAT_ID 1097/1097, FLASH_ATTN_EXT 4465/4465,
`clock64()` 이후 SLEEP 포함). Llama-3.2-1B·Gemma-3-1B·LFM2-1.2B·Qwen3-0.6B의 perplexity가 SYCL과 네 자리까지 같다.
llama.cpp **학습**(`llama-finetune`, 전체 파인튜닝)이 SYCL과 같은 손실·속도로 돌고 실행마다 비트 단위로 같다.
`test-backend-ops grad`는 CPU 백엔드도 실패하는 항목에서만 실패한다.

2주 전 같은 빌드는 SYCL의 약 60%였고, Inkling 생성은 1.3 t/s였다.

## 경과

| 날짜 | 단계 |
|---|---|
| 11-25 | 평가 시작 |
| 11-27/28 | HeCBench CUDA 프로그램 570개 무수정 실행: OpenGPU 323개 완주, chipStar 272개([결과](arc-pro-b70.ko.md)). 한 배치가 GPU 장애를 반복(2시간 5,497회 리셋) → GPU 장애 가드와 운영 규칙([사고 기록](arc-pro-b70-incidents.ko.md)) |
| 11-30 .. 12-01 | OpenGPU 밖 플랫폼 측정(PyTorch XPU, llama.cpp SYCL/Vulkan, vLLM): 아래 "B70 플랫폼 메모" |
| 12-02 | OpenGPU로 llama.cpp CUDA 백엔드: 모델 연산 31종 중 30종 통과, 생성 SYCL의 46-77%. SYCL이 멈추는 비연속 OUT_PROD에서도 OpenGPU로 GPU 학습 동작 |
| 12-03 밤 | Intel용 실행 형태(행렬-벡터 블록당 워프 4→2), 32비트 내장 함수: MoE 생성 SYCL 도달(PR #17) |
| 12-03 | 하드웨어 half→float와 IGC 오컴파일 우회(#18), 정사각 f32 GEMM 타일(#19), XMX MoE 그룹 행렬곱 Q4_K·Q5_K·IQ2_S·IQ3_S(#20, #21), GGML 10개 형식 행렬곱 내 압축 해제(#22, #27), `clock64()`(#24), MoE 행 정렬 교체(#25), XMX FlashAttention `OCU_OP_ATTENTION`(#26), 2바이트 정렬 블록의 정렬 로드와 최종 행렬-벡터 구성(#28과 이 문서) |

## OpenGPU에 추가된 것

- `ocublasGemmGroupedQ4K / Q5K / IQ2S / IQ3S`: XMX(DPAS) MoE 행렬곱. 전문가별 행 정렬, 전문가마다 최대 8개 작업그룹 분산
- `ocublasGemmQuant`(q8_0, q4_0, q4_1, q5_0, q5_1, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL)와 `ocublasGemmQ8`: k단계마다 64x64
  가중치 타일을 로컬 메모리에 한 번 풀어 16개 서브그룹이 공유하는 행렬곱. 작업그룹이 적고 K가 길면 split-K
- `OCU_OP_ATTENTION` / `ocublasAttentionF16`: 로컬 메모리 없는 XMX FlashAttention. 헤드 32-256, GQA, 마스크 선택
- SPIR-V 경로의 `clock64()`(OpReadClockKHR), 32비트 `__byte_perm`·SWAR 바이트 함수, IGC 2.41 오컴파일 가드가 있는
  binary16 하드웨어 변환
- 새 블록 dtype(OCU_DT_Q4_K .. Q5_1), `OCU_OPS_MAX_TENSORS` 5, 규격 문서 갱신

llama.cpp 쪽은 패치 하나 `experiments/2026-12-03/llama-opengpu-intel.patch`(llama.cpp 559afe3 기준: mmvq.cu,
vecdotq.cuh, mmq.cu, ggml-cuda.cu, fattn.cu, sleep.cu). MUL_MAT_ID, 양자화 MUL_MAT, FLASH_ATTN_EXT를 위 함수로
보내고, 행렬-벡터 실행 형태용 Intel 표를 더한다.

## 재현

1. OpenGPU 빌드(`docs/` 빌드 안내), Intel compute-runtime의 OpenCL ICD 사용
2. llama.cpp 559afe3 소스 루트에서 `patch -p0 < llama-opengpu-intel.patch`
3. OpenGPU CMake 툴체인으로 구성: `-DCMAKE_TOOLCHAIN_FILE=<opengpu build>/toolkit/cmake/OcuCUDA.cmake -DOCU_TARGET=spirv
   -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_NO_VMM=ON
   -DGGML_CUDA_NO_PEER_COPY=ON -DBUILD_SHARED_LIBS=OFF`, 빌드는 `OCU_SPV_KEEP_GOING=1`
4. 실행 환경 `OCU_COMPUTE_CAPABILITY=7.0`, `OCU_PREBUILD_THREADS=0`(남은 과제 참조)

모든 실험의 스크립트·프로토타입 커널·결과표는 `experiments/2026-12-03/`에 있다(`README.md`에 exp 10~30 순서대로).

## 노하우

측정
- 무작위 데이터를 쓴다. Xe2 메모리 압축 때문에 상수 데이터는 DRAM보다 빨리 읽힌다.
- 클럭을 예열하고(수백 회 실행) 누산기가 큰 커널은 `-cl-intel-256-GRF-per-thread`로 빌드한다. 같은 커널이 찬 클럭·기본
  레지스터에서 6-10, 예열·256 GRF에서 63-73 TFLOPS였다.
- 작은 행렬의 `test-backend-ops perf`는 캐시로 부풀려진다. 모델 단위 실행으로 판단한다.
- GPU는 의존 커널을 약 0.3 us 간격으로 시작한다. 소형 모델 생성은 실행 비용이 아니라 GPU 시간이 병목이다.

Xe2 커널
- `cl_intel_subgroup_matrix_multiply_accumulate`와 2D 블록 읽기(`cl_intel_subgroup_2d_block_io`)로 f16 60-90 TFLOPS.
  DPAS 누산기 배치(레인=열, 성분=행)가 곧 A 피연산자 배치라서 softmax나 압축 해제 결과를 로컬 메모리 없이 다음 DPAS에 넣는다.
- 행렬곱 안에서 압축을 푸는 쪽이 "풀고 나서 행렬곱"보다 빠르다. 별도 패스의 메모리 왕복이 사라진다.
- 2바이트 정렬 데이터는 4바이트 정렬 워드로 읽고 시프트한다. 2바이트 로드 두 번은 느리고, 정렬 2로 선언한 4바이트 로드는
  드라이버가 바이트로 쪼개 3배 느리다.
- NVIDIA용으로 맞춘 실행 표는 Intel에서 블록당 워프를 줄이는 게 좋다(행렬-벡터: 워프 1-2, 행 1-2).
- NVIDIA 단일 명령 함수를 64비트·바이트 루프로 흉내 내면 비싸다. 32비트 SWAR로 쓴다.
- 주 커널이 빨라지면 정렬·카운트·단일 스레드 스캔 같은 작은 준비 커널이 병목이 된다.
- MoE는 토큰이 일부 전문가에 몰린다. 전문가별 행을 여러 작업그룹에 나눈다.
- IGC 2.41은 한 커널에 half→float 하드웨어 변환이 여럿이면 일부 K-quant 커널을 틀리게 컴파일한다.

xe 드라이버 안전
- GPU 페이지 폴트 한 번이 드라이버 리셋 전까지 GPU 전체를 못 쓰게 만들 수 있다. 첫 장애에서 멈추고(`/sys/class/devcoredump`)
  자동 재시도하지 않는다. OpenGPU 장애 가드는 덤프가 있으면 GPU를 거부한다.
- 메모리를 바닥까지 쓰지 않는다. 몇 MiB만 남은 상태에서 비동기 복사가 복사 엔진 장애를 냈다.

## 효과가 없었던 시도(기록용)

gated delta-net 토큰 루프 소프트웨어 파이프라이닝(레지스터 압박으로 느려짐), Q6_K 그룹 커널(MMQ의 2배 느림), IQ4
select 조회, 정렬 2의 4바이트 로드, 디코딩용 벡터 FlashAttention, 헤드 256의 Q 재읽기, 실행별 이벤트 생략, Level Zero
직접 제출 설정(업스트림 xe 드라이버에서 효과 없음). 수치는 실험 README.

## 남은 과제

- gated delta-net(Qwen3.6 선형 어텐션)이 SYCL보다 약 30% 느리다. llama.cpp 청크 커널은 Ampere MMA가 필요하므로 XMX 청크
  커널이 필요하다.
- 소형 모델 생성(Qwen3-0.6B 0.77배, Llama-3.2-1B 0.94배): 작은 행렬의 행렬-벡터 효율
- 백그라운드 커널 사전 빌드와 함께 생기는 종료 시 멈춤(`OCU_PREBUILD_THREADS=0`으로 회피)
- 상위 반영: llama.cpp CUDA 백엔드에 벤더 라이브러리 훅이 필요하다.
- Qwen4-35B-A3B 후속(2026-12-05): [qwen4-arc-pro-b70.ko.md](qwen4-arc-pro-b70.ko.md). 모든 연산이 정확하지만 SYCL(`GGML_SYCL_F16=ON`
  빌드)이 더 빠르다. 양자화 KV·디코드 FlashAttention, gated delta-net, 배치 디코드는 #30~#34.

## B70 플랫폼 메모(OpenGPU 밖)

같은 GPU에서 측정: PyTorch XPU bf16 행렬곱 최대 158.6 TFLOPS(230 W 지속 125.8), int8 291.5 TOPS, 장치 복사 1,147 GB/s,
고정 메모리 복사는 일반의 8배. Qwen3.6-35B-A3B QLoRA가 전문가별 NF4(20 GiB)로 32 GB 한 장에 들어가고 16k에서 400+ tok/s.
llama.cpp SYCL은 32k 문맥에서 생성 속도 77% 유지. 프롬프트는 Vulkan, 생성은 SYCL이 빠름. llama.cpp는 MoE 동시 요청
확장이 약하고(4명 1.45배) 8명 이상은 vLLM XPU가 낫다. 장시간 안정(학습 2.6시간 오류 0, 최고 79도).
