# Arc Pro B70에서 Qwen4-35B-A3B: OpenGPU 대 llama.cpp SYCL (2026-12-04 ~ 12-05)

[English](qwen4-arc-pro-b70.md)

Qwen4-35B-A3B는 2026-12-03에 새 연산(희소 attention 색인, 다중 갈래 잔차 연결, n-gram 임베딩)과 함께 공개됐다. 이 문서는 Intel Arc Pro B70 한 장에서 llama.cpp가 이 모델을 OpenGPU(llama.cpp CUDA 백엔드를 SPIR-V로 변환)로 돌릴 때와, Intel이 지원하는 경로인 llama.cpp SYCL 백엔드로 돌릴 때를 비교한 기록이다.

**요약.** OpenGPU는 Qwen4의 모든 연산을 정확하게 계산한다(연산 시험 22,467 / 22,467, perplexity·HumanEval 동일). 60분 연속 서비스도 오류 없이 마쳤다. 하지만 더 빠르지는 않다. 제대로 빌드한 SYCL이 입력 처리(1.13배), 생성(1.07배), 특히 동시 디코딩(8시퀀스 1.7배)에서 앞선다. 격차는 FlashAttention과 Gated DeltaNet 커널에 있고 #30~#34로 추적한다.

## 환경

| | |
|---|---|
| GPU | Intel Arc Pro B70 32 GB, Linux 7.0 `xe`, compute-runtime 26.35, oneAPI 2026.2 |
| llama.cpp | 017c3a785 (2026-12-04) |
| OpenGPU 빌드 | CUDA 백엔드 + [`llama-opengpu-intel.patch`](experiments/2026-12-03/llama-opengpu-intel.patch)(이 llama.cpp에서는 `mmvq.cu` 한 부분을 손으로 다시 적용), 절차는 [B70 최종 보고](arc-pro-b70-final.ko.md)와 같음 |
| SYCL 빌드 | `-DGGML_SYCL=ON -DGGML_SYCL_F16=ON` (아래 빌드 주의 참고) |
| 모델 | `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_XL (n-gram 표 포함 33.7 GiB, n-gram 표는 호스트 메모리에 둠) |

측정은 `llama-bench -fa 1 -r 3`을 순서를 바꿔 두 번 돌렸다. 약 10시간의 실행 동안 GPU 장애는 없었다.

## 속도

| tok/s | SYCL (F16) | OpenGPU | OpenGPU / SYCL |
|---|---|---|---|
| pp512 | 2,390 | 2,113 | 0.88 |
| pp4096, ubatch 512 | 2,400 | 2,115 | 0.88 |
| pp4096, ubatch 2048 | 2,707 | 2,390 | 0.88 |
| tg128 | 78.1 - 79.3 | 73.4 - 73.6 | 0.93 |
| 문맥 32K에서 pp512 | 1,465 | 1,294 | 0.88 |
| 문맥 32K에서 tg64 | 52.0 | 49.2 | 0.95 |

배치 디코딩(`llama-batched-bench -npp 512 -ntg 128`, 합계 생성 tok/s):

| 시퀀스 | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| SYCL (F16) | 62 | 96 | 128 | 159 | 203 | 246 |
| OpenGPU | 67 | 95 | 115 | 124 | 119 | 143 |

OpenGPU는 3~6시퀀스에서 더 늘지 않는다(#33). 슬롯 4개 `llama-server`에서 동시 요청 4개의 합계 처리량이 2개일 때보다 낮았다.

### 시간이 어디서 드는가

연산 단독 측정(`test-backend-ops perf`, us/run)이 모델 수치를 설명한다.

| 연산, 형태 | SYCL (F16) | OpenGPU |
|---|---|---|
| `MUL_MAT_ID` q4_K, 전문가 128 중 8, n=4 / 32 / 512 | 95 / 433 / 728 | **41 / 284 / 675** |
| `GATED_DELTA_NET` 헤드 4, 2048토큰 | 636 | 1,877 (#32) |
| `FLASH_ATTN_EXT` hsk 256, kv 32K, nb 1, f16 KV | 539 | 1,055 (#31) |
| 같은 형태, nb 4 | 524 | 2,066 (#31) |
| 같은 형태, nb 1, q4_0 KV | 90 | 3,328 (#30) |

이전 B70 작업에서 최적화한 MoE 행렬곱(XMX 그룹 GEMM, 행렬곱 안 압축 해제)은 OpenGPU가 더 빠르다. 하지만 Qwen4는 40층 중 30층이 Gated DeltaNet이고 이 연산이 2.5~3배 느려서 이득을 넘어선다.

## 정확성과 안정성

- `test-backend-ops test -b CUDA0` 전체: 22,467 / 22,467 통과. Qwen4의 새 연산(`LIGHTNING_INDEXER`, `DSV4_HC_*`, `TOP_K_MASK`, `GATED_DELTA_NET`, `SSM_CONV`, `CUMSUM`, `FILL`, `SOFTPLUS`)은 모두 GPU에서 돈다. 017c3a785의 SYCL 백엔드에는 `TOP_K_MASK`가 없어 다른 GPU 연산으로 풀어 쓴다(그래프 노드 약 300개 증가, 몇 % 느림. 업스트림 [PR #33697](https://github.com/ggml-org/llama.cpp/pull/33697)이 커널을 추가한다).
- Perplexity(wikitext-2, 문맥 2048, 40청크): OpenGPU 6.2280, SYCL 6.2243(기본 F32 빌드).
- HumanEval(164문항, 추론 끔, temperature 0): OpenGPU 92.1 %, SYCL 92.7 %(기본 F32 빌드). OpenGPU에서 `reasoning_effort` low 93.9 %, high 98.2 %.
- 60분 연속 `llama-server` 요청(입력 1K~16K토큰): 468건, 오류 0, 5분 구간 생성 속도 ±3 % 이내, 약 204 W, VRAM 센서 최고 86°C.

## 긴 문맥

- f16 KV로 262,144토큰 문맥이 올라간다. 524,288토큰 f16 문맥은 메모리에 들어가지 않는데, 메모리 부족 오류 대신 "unspecified launch failure"로 중단된다(#34).
- q8_0 KV는 OpenGPU를 오히려 느리게 만든다(32K 생성 49.1 → 30.9 tok/s). 양자화 KV FlashAttention이 SYCL보다 14~37배 느리기 때문이다(#30). q8_0 KV로 48.5만 토큰 입력을 SYCL(기본 F32 빌드)은 25분에 처리했고, OpenGPU는 1시간 동안 38만 토큰까지 처리했다.
- 비밀번호 찾기(wikitext 속 문구): 32K, 118K, 181K, 250K, 262K에서 찾았고 SYCL로는 485K에서도 찾았다. 특정 241K 건초 더미 하나는 백엔드·KV 종류와 무관하게 5/5 실패했지만, 같은 길이의 다른 구간은 통과했다. 길이 한계가 아니라 입력에 따른 실패이므로, 길이마다 건초 더미를 여러 개 써야 한다.

## 기타 관찰

- MTP(`--spec-type draft-mtp`, Q8_0 MTP 헤드): 초안 수락률 약 50 %, 두 백엔드 모두 생성이 15~20 % 느려진다. 이 카드에서는 끄는 것이 낫다.
- Intel 자체 서빙 스택은 아직 Intel GPU에서 Qwen4를 돌리지 못한다. vLLM XPU는 `Qwen4Exp currently supports CUDA and ROCm only`를 낸다([vllm#54595](https://github.com/vllm-project/vllm/issues/54595)). Intel의 AutoRound MXFP4 체크포인트는 GGUF로 변환되지 않는다([llama.cpp#33764](https://github.com/ggml-org/llama.cpp/issues/33764)). 실제로 쓸 수 있는 경로는 llama.cpp + unsloth GGUF다.
- Qwen4는 추론 강도 off·low·high에서 한국어 답에 중국어 단어를 섞는다. 한자·가나·키릴 토큰을 `logit_bias`로 막으면(어휘 248,320개 중 77,808개, UTF-8 조각 포함, 한글과 CJK 문장부호 제외) 속도·정답률 변화 없이 사라진다.

## 빌드 주의: `GGML_SYCL_F16`

llama.cpp SYCL 백엔드는 기본값이 `GGML_SYCL_F16=OFF`다. 이 상태로는 B70에서 Qwen4 입력 처리가 절반 정도(pp4096 2,400~2,709 대신 1,123~1,352 tok/s)이고 생성은 같다. 우리의 첫 Qwen4 비교가 이런 빌드를 써서 OpenGPU가 입력 처리 1.6~1.8배 앞선다고 잘못 보였다. 위 수치는 바로잡은 빌드의 값이다. 이전 B70 보고서들의 SYCL 기준은 F16을 켠 빌드였다.

## 열린 이슈

- #30 양자화 KV FlashAttention (14~37배)
- #31 디코드형 FlashAttention, GQA 그룹당 2~8행 (2.3~4배)
- #32 `GATED_DELTA_NET` 입력 처리 (2.5~3.1배)
- #33 배치 디코드가 3~6시퀀스에서 정체
- #34 메모리 부족을 launch failure로 보고
