# Intel Arc Pro B70의 GPU 장애와 거기서 배운 것
[English](arc-pro-b70-incidents.md)

[결과 문서](arc-pro-b70.ko.md)에 쓴 B70은 다른 작업과 GPU를 함께 쓰는 장비다. 2026-11-28부터 12-01까지 실험 중에 Intel 드라이버 결함 두 가지를 만났다. 무슨 일이 있었는지, 근거, OpenCuda에서 바꾼 것, 지금 지키는 규칙을 적는다. 시각은 UTC.

| | |
|---|---|
| GPU | Intel Arc Pro B70(Battlemage G31), 32 GB, PCIe 5.0 x16 |
| 커널 드라이버 | Linux 7.0.0-30, `xe`, GuC 70.58.0, `wedged_mode` 1(기본값) |
| 사용자 영역 드라이버 | compute-runtime 26.35.39758.21(Level Zero 1.34.0, OpenCL), IGC 2.41.16 |

## 장애

| 시각(UTC) | 계기 | GPU에서 일어난 일 | 복구 |
|---|---|---|---|
| 2026-11-28 | OpenCuda로 HeCBench 일괄 실행, 실패한 프로그램을 2~3분마다 다시 실행 | 변환 커널의 페이지 폴트, 약 2시간 동안 GPU 리셋 5,497회, 같은 GPU의 다른 작업도 실패 | 장비 관리자가 드라이버 재설정 |
| 2026-11-30 04:43 | btree-cuda(OpenCuda) 1회 실행 | 페이지 폴트 62건 뒤 드라이버 자신의 복사 작업이 657번 시간 초과, GT 리셋 438회에도 회복 못 함([#10](https://github.com/ailab-kr/opencuda/issues/10)) | 약 2시간 뒤 드라이버 재적재 |
| 2026-11-30 13:20, 13:52, 14:00 | PyTorch XPU 학습(Qwen3.6-35B-A3B QLoRA, 32k 토큰, `save_on_cpu`), OpenCuda 미사용 | 복사 엔진이 매핑되지 않은 명령 버퍼 페이지로 점프, 프로세스 장치 상실([#11](https://github.com/ailab-kr/opencuda/issues/11)) | 엔진 리셋, 자동 |
| 2026-11-30 20:06 | 최소 재현 프로그램 `tools/repro/xpu_vram_exhaustion_copy.py` | 여유 약 5 MiB에서 11초 만에 같은 복사 엔진 폴트 | 엔진 리셋, 자동 |

## 드라이버 결함 두 가지

**1. 폴트 하나가 GPU 전체를 멈춘다([#10](https://github.com/ailab-kr/opencuda/issues/10)).** 한 프로세스의 페이지 폴트 뒤, 이후 모든 프로세스(OpenCuda든 PyTorch든)가 작은 할당은 되지만 256 MiB 채우기·복사가 `UR_RESULT_ERROR_OUT_OF_RESOURCES`로 실패했다. 커널 로그에는 `Kernel-submitted job timed out` 반복, 회복하지 못하는 GT 리셋, `WARNING ... xe_guc_submit.c:1580 at guc_exec_queue_timedout_job`. 드라이버 재적재(root)만 통했다. 기대 동작: 폴트를 낸 프로세스만 끝나고 GPU는 계속 쓸 수 있어야 한다.

**2. 메모리가 거의 바닥나면 복사 엔진이 매핑되지 않은 명령 버퍼로 간다([#11](https://github.com/ailab-kr/opencuda/issues/11)).** 장치 코어덤프 3건 모두 복사 엔진의 마지막 명령이 `MI_BATCH_BUFFER_START`(`IPEHR 0x18800101`)이고 `RING_BBADDR`가 매핑되지 않은 페이지(읽기, PTE 단계)다. 명령 버퍼는 사용자 영역 드라이버의 것이라 응용 프로그램의 주소로는 생길 수 없다. 재현 프로그램으로 조건을 확인했다.

| 조건 | 결과 |
|---|---|
| 장치 메모리 여유 약 37 MiB, 64 MiB 할당 + 비동기 복사 150초 | 복사 26,880회, 깨끗한 메모리 부족 오류 8,959회, 폴트 없음 |
| 여유 약 5 MiB, 같은 반복 | 11초 안에 복사 엔진 폴트 |
| QLoRA 학습 32k(고정·일반 호스트 메모리 모두) | 폴트 3/3 |
| QLoRA 학습 24k(최대 29.35 GiB) | 폴트 없음 |

GPU 하드웨어는 이상 징후가 없었다. 매번 복구 뒤 점검을 통과했고, 장시간 부하(학습 2시간 39분·422 tok/s, 서비스 30분·856요청)도 오류 없이 최고 79°C였다.

## btree-cuda가 폴트를 낸 이유

btree-cuda(HeCBench)는 다른 warp가 고치는 중인 트리 노드를 잠금 없이 일반 읽기로 읽고(`volatileRead`가 실제로는 volatile이 아님), 스핀 잠금은 NVIDIA의 warp 간 진행 보장에 기댄다. B70에서는 반쯤 쓰인 자식 번호를 읽어 노드 풀(4 GB) 밖 약 12 GB 범위에서 폴트를 냈다. chipStar도 이 프로그램에서 실패했다. 이런 프로그램은 [#12](https://github.com/ailab-kr/opencuda/issues/12)에 정리했다. `tools/bench/hecbench_hang_risk.py`가 소스 검사로 15개를 찾고, `tools/bench/hecbench_skip_b70.txt`는 이를 11/28에 폴트·시간 초과가 난 27개와 합친 목록(39개)이다.

## OpenCuda에서 바꾼 것

- OpenCL 백엔드는 프로세스 안의 첫 장치 쪽 실패 뒤 GPU에 작업을 보내지 않고, 표시 파일을 남기며, 표시 파일이나 Intel GPU 폴트 덤프가 있는 동안 다음 프로세스는 드라이버에 닿기 전에 GPU를 거부한다(7d05cfb, f834e28, 시험 3dd67fe, b9810cc). B70에서 확인: 폴트 덤프가 있을 때 거부, 덤프를 비운 뒤 GPU 시험 22/22 통과.
- `tools/bench/hecbench_compare.sh`는 같은 근거로 시작하지 않거나 현재 프로그램 뒤 멈추고(2c8b273), 프로그램마다 한 번만 돌린다.

## 함께 쓰는 GPU에서 지키는 규칙

1. GPU 작업은 한 번에 하나, 작은 입력부터.
2. 첫 GPU 폴트에서 멈춘다. 자동 재시도·재개 반복 금지, 작업 중인 GPU 프로세스를 강제 종료하지 않는다(`timeout -s INT`).
3. 장치 메모리를 남긴다: 최소 수백 MiB(결함 2).
4. `hecbench_skip_b70.txt`의 프로그램은 합의하고 지켜보는 실행이 아니면 뺀다.
5. 폴트 뒤에는 다음 작업 전에 커널 로그부터 본다. 열화된 GPU에서는 OpenCuda든 아니든 모든 프로그램이 실패한다.
