# Rebellions NPU 백엔드 설계

**상태(2026-11-21): 공개 자료만으로 만든 1차 구현이다. NPU 장비와 RBLN SDK에서는 아직 한 번도 실행하지 않았다.**

| 무엇 | 상태 |
|---|---|
| 연산 모듈(`tools/rbln/ocu_rbln_ops.py`) | CPU의 PyTorch에서 검증. 99개 서술자, 390개 확인 통과. 일부러 망가뜨린 모듈 4종은 모두 잡아냄 |
| C 백엔드(`rbln_backend.c`, `rbln_load.c`) | C11 `-Wall -Wextra -Wpedantic -Wshadow` 타입 검사만 통과. 빌드·실행은 하지 않음 |
| 아래 "확인 필요" | 장비에서 확인하기 전에는 사실로 쓰지 않는다 |

## 1. 칩과 SDK (공개 자료)

| 제품 | 형식 | 성능 | 메모리 | 전력 |
|---|---|---|---|---|
| ATOM-Max (RBLN-CA25) | PCIe 카드 | FP16 128 TFLOPS, INT8 512 TOPS | GDDR6 64GB, 1TB/s | 350W |
| ATOM+ (RBLN-CA22) | PCIe 카드 | — | — | — |
| REBEL-Quad (RBLN-CR*) | 칩렛 4개 | FP8 약 2 PFLOPS(FP16 약 1 PFLOPS) | HBM3E 144GB, 4.8TB/s | 자료마다 300~600W |

SDK(docs.rbln.ai):

- **컴파일러(`rebel-compiler`, Python):**
  - `rebel.compile_from_torch(mod, input_info=..., npu="RBLN-CA25")`로 `.rbln` 파일을 만든다.
  - `npu`를 지정하면 NPU가 없는 PC에서도 컴파일할 수 있다.
  - `input_info`에 여러 설정을 넘기면 버킷이 생긴다. 컴파일한 모델 하나에 런타임이 여러 개 생기고, C API의 `input_info_index`로 고른다.
  - 설치하려면 RBLN 포털 계정이 필요하다(`pypi.rbln.ai`).
- **런타임 C API:**
  - 헤더는 `rbln/rbln.h`, 라이브러리는 `librbln_runtime.so`, 패키지는 `rbln-sdk`다. Debian/Ubuntu만 지원한다.
  - `rbln_create_model(path)` → `rbln_create_runtime(model, name, device_id, input_info_index)` → `rbln_get_input`/`rbln_set_input` → `rbln_run` → `rbln_get_output` 순서로 쓴다.
  - 런타임 버전은 `.rbln`을 만든 컴파일러 버전과 같아야 한다.
- **장치 메모리 API:** 없다. 런타임이 입출력 버퍼를 가진다.
- **정밀도:** FP16과 BF16 중심이다. FP32 모델은 컴파일할 때 FP16으로 바뀐다. C API의 자료형 목록에는 bf16이 없다.
- **사용자 정의 커널:** Triton이 있지만 vLLM 서빙 안의 경로다. SIMT 스레드 모델과 공개 ISA는 없다.

## 2. OpenCuda에서의 자리

GPU식 스레드가 없는 칩이라 **연산 표 경로**(`docs/spec/op-table.md`)로만 들어온다. 지원 단계로는 B0, B3(연산 표)이고 B1·B2는 해당하지 않는다.

- **커널 없음:** `module_load`, `kernel_launch`는 `NOT_SUPPORTED`다. 그래서 CUDA 커널 소스를 그대로 돌리지는 못한다.
- **연산 5개:** GEMM, ADD, MUL, RMS_NORM, SOFTMAX. ROPE는 `NOT_IMPLEMENTED`, QMATMUL은 `NOT_SUPPORTED`다. npusim과 같다.
- **LLM 추론:** 라이브러리 층(BLAS)이 연산 표를 거쳐 돌린다. 시간의 86~98%가 GEMM이다.

## 3. 대응

| 연산 표 | RBLN | 메모 |
|---|---|---|
| `plan` | 서술자 → JSON → `tools/rbln/ocu_rbln_compile.py` → `rebel.compile_from_torch` → `.rbln` | 서술자 해시로 캐시한다(`OCU_RBLN_CACHE`, 기본 `/tmp/ocu-rbln-cache`). 처음 한 번만 컴파일하고 몇 초 걸린다(`needs_plan_ms = 5000`) |
| VAR_ROWS | 행 버킷 `1, 2, 4, …, M`을 `input_info` 목록으로 컴파일하고, 버킷마다 런타임 하나를 둔다 | `execute`는 다음 버킷까지 행을 0으로 채운다. 연산마다 행이 독립이라, 채운 행은 실제 행을 바꾸지 않는다(검증함) |
| `execute` | 입력 슬롯을 `rbln_get_input(rt, i)` 버퍼에 채우고 `rbln_run`을 부른 뒤, `rbln_get_output(rt, 0)`에서 실제 행을 복사한다 | 동기 실행이고, 큐 순서는 한 잠금으로 지킨다(npusim 모델) |
| 장치 메모리 | 백엔드가 가진 호스트 메모리(256바이트 정렬)와 할당표 | C API에 장치 할당이 없어서 연산마다 텐서가 런타임 버퍼를 오간다 |
| GEMM `alpha = beta = 0` | NPU를 쓰지 않고 C를 0으로 채운다 | |
| 계획 실패 | 컴파일 도구의 종료 코드로 구분한다. 2 → `NOT_SUPPORTED`, 3(컴파일러 없음) → `NOT_IMPLEMENTED`, 그 밖 → `UNKNOWN` | `OCU_RBLN_VERBOSE=1`이면 컴파일러와 런타임의 오류 문구를 출력한다 |

연산 모듈이 지키는 규격:

- **GEMM:** 곱을 binary32로 누적하고, `alpha*acc + beta*C`를 C의 dtype으로 한 번만 반올림한다. `beta = 0`이면 C를 입력으로 받지 않는다(읽지 않음). `alpha = 0`이면 A와 B를 받지 않는다.
- **RMS_NORM, SOFTMAX:** binary32로 줄인 뒤 한 번 반올림한다.

## 4. 정밀도 정책 (가장 중요한 미확인 사항)

규격은 f32 입력이면 f32로 누적하라고 요구한다(5.2). 그런데 SDK는 FP32 모델을 FP16으로 바꾼다. 그래서 다음과 같이 둔다.

- **기본으로 받는 입력:** f16만 받는다. 출력은 f16, GEMM은 f32 출력도 받는다(혼합). 누적 형식은 f32로 **선언만** 했다.
- **f32와 bf16 입력:** `NOT_SUPPORTED`다. `OCU_RBLN_DTYPES=f16,f32,bf16`으로 켜서 장비에서 측정할 수 있다.
- **장비에서 할 첫 측정:** `test_ops rebellions`로 다음을 확인하고, 결과에 따라 선언을 고친다.
  - f16 GEMM이 f32 누적의 DOT 한계 안에 드는지. 실패하면 누적 형식을 f16으로 선언한다.
  - ADD/MUL이 정확히 반올림되는지(EXACT)
  - SOFTMAX와 RMS가 ROW 한계 안에 드는지
  - f32 입력을 켰을 때 f32 등급을 만족하는지

## 5. 확인 필요 (장비에서)

| 항목 | 지금의 가정 |
|---|---|
| 장치 수 | C API에 장치 수 함수가 없다. `OCU_RBLN_DEVICES`가 있으면 그 값을, 없으면 `/dev/rbln0, /dev/rbln1, …`의 개수를 쓴다(장치 노드 이름은 가정) |
| `RBLNDType` 번호 | 문서의 순서대로 INT8 = 0, FLOAT16 = 1, FLOAT32 = 2 …로 가정했다. 지금 코드는 번호를 쓰지 않고, 바이트 수(`rbln_get_layout_nbytes`)만 맞춰 본다 |
| 입출력 버퍼의 배치 | 꽉 채운 행 우선 순서로 가정했다. 계획할 때 버퍼 크기가 기대와 다르면 계획을 거절한다 |
| `rbln_get_input` 버퍼에 직접 써도 되는가 | 그렇다고 가정했다(문서에 소유권이 적혀 있지 않음). 안 되면 `rbln_set_input`으로 바꾼다 |
| 버킷 순서 | `input_info` 목록 순서 = `input_info_index`로 가정했다 |
| 연산 하나씩 컴파일할 때의 비용 | 측정한다(컴파일 시간, `rbln_run` 한 번의 고정 비용) |
| 장치 메모리 용량 | C API에 없다. `mem_info`는 0을 돌려준다 |

## 6. 다음 단계

1. **장비(또는 클라우드)와 포털 계정 확보:**
   - `pip install rebel-compiler`, `apt install rbln-sdk`
   - `-DOCU_BACKEND_REBELLIONS=ON`으로 빌드
   - `ctest -R "ops_rebellions|rbln_op_modules"` 실행
2. **4장의 정밀도 측정과 5장의 확인 항목을 정리**하고 이 문서를 고친다.
3. **속도:** 연산마다 호스트를 오가는 비용을 줄인다.
   - 연이은 연산(예: GEMM → ADD → RMS_NORM)을 그래프 하나로 묶어 컴파일하는 "융합 계획"을 둔다. 연산 표 다음 판의 후보다.
   - `rbln_async_run`과 비동기 런타임을 쓴다.
4. **ROPE**와 **INT8/FP8 GEMM**(QMATMUL)을 추가한다.

## 출처

- Rebellions ATOM-Max 제품 페이지와 제품 소개서: https://rebellions.ai/rebellions-product/atom-max/
- RBLN SDK 문서: https://docs.rbln.ai/
  - C API, C/C++ 설치
  - Python API(`compile_from_torch`, `Runtime`)
  - 지원 연산
- REBEL-Quad 분석: TechInsights, Jon Peddie Research, 디지털데일리(2025-11)
