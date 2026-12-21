# cmlr — Dual Return LiDAR를 이용한 구면 볼록거울 검출 및 반사 오류 보정

다중 시점 Dual Return LiDAR와 구면 피팅으로 곡면(구면 볼록) 거울의 반사 오류점을 찾아 실제 위치로 되돌리는 알고리즘과, 이를 평가하는 Ouster OS1-32 Rev6 기반 시뮬레이터의 코드이다. 방법과 실험의 근거는 [`docs/research_design.md`](docs/research_design.md)(연구 설계서)에 있고, 코드의 주석에 적힌 "design §6.7" 같은 절 번호는 이 문서를 가리킨다.

## 설치

Python 3.11 이상.

```
pip install -e .
pip install pytest        # 시험용
```

의존성은 `numpy`, `scipy`, `matplotlib`뿐이다(`pyproject.toml`). 논문의 결과를 만든 정확한 버전(Python 3.13.2)은 `requirements.txt`에 있다: `pip install -r requirements.txt && pip install -e . --no-deps`.

## 빠른 시작

```
python examples/quickstart.py
```

거울 반경 1 m 장면을 세 시점에서 시뮬레이션하고, 전체 방법을 실행해 정답과 비교한다. 출력 예:

```
status            : restored (views used: 1)
estimated sphere  : R = 0.993 m (true 1.000 m), centre error 0.8 cm
ghost points      : 824 true, 824 restored, 0 normal points moved
restoration error : median 1.8 cm (before: 569 cm)
```

여러 번 촬영(시점 여러 개 × 시점마다 반복 프레임)은 `cmlr.sim.capture`로 한다:

```python
from cmlr.sim import ReturnModel, capture, orbit_poses, line_poses, look_at_pose

poses = orbit_poses(mirror.apex, (0, 20, -20, 30, -30))   # 거울 꼭짓점의 수직축 둘레로 센서를 돌림
# poses = line_poses(start_pose, step=[0, 0.5, 0], n=4)   # 방향을 유지한 채 0.5 m씩 옆으로 이동
session = capture(scene, poses, frames_per_view=5,        # 시점마다 5번 촬영 (시점별 목록도 가능)
                  model=ReturnModel("B"), rng=rng, physics="L2")  # "L3": 빔 폭 포함
session.frames_by_view                 # process()의 입력
session.observations(n_views=2)        # 앞의 두 시점만 쌓은 관측값
session.region(0, mirror_index)        # 시점 0에서 거울 앞면에 맞은 빔(정답, 평가용)
```

광선 추적은 시점마다 한 번, 귀환 합성(잡음)은 프레임마다 새로 하므로 반복 프레임은 잡음만 다르다.

코드에서 쓰는 방법:

```python
from cmlr.pipeline import process

result = process(frames_by_view)      # 시점별 Dual Return 프레임 목록 (첫 시점이 보정 대상)
result.status                         # "restored", "insufficient", "no_rim", "rejected", ...
result.point                          # (2, N, 3) 보정된 점 (반사 오류점만 이동)
```

## 코드 구조

방법은 처리 순서대로 네 단계로 나뉘고, 단계마다 패키지 하나가 대응한다. 시뮬레이터와 평가 코드는 방법과 분리되어 있으며, 방법 코드는 정답 정보를 읽지 않는다.

```
src/cmlr/
├── preprocessing/          1단계 전처리 — 관측 정리, 이중 귀환 분리
│   └── returns.py              Observations, split_returns                    §6.2
├── estimation/             2단계 구면 추정 — 거울 구면과 그 신뢰도
│   ├── clustering.py           DBSCAN (표면 후보 군집)                          §6.3
│   ├── sphere_ransac.py        4점 구면 RANSAC (이상치 제거)                     §6.4
│   ├── sphere_fit.py           선형 · 직교거리 · 빔 거리 잔차(제안) 피팅           §4.4, §6.7
│   ├── sphere_estimation.py    후보 → 군집 → RANSAC → 피팅 → 단일 귀환 보강      §6.2–6.4, §6.7
│   └── sufficiency.py          정보 충분성 지표와 채택 규칙                       §6.5
├── detection/              3단계 거울 인식 — 반사 영역과 거울 여부
│   ├── rim.py                  테두리 프레임으로 반사 영역 추정                    §6.9
│   └── discrimination.py       직접 관측 일치도로 거울/투명면 판별                 §6.8
├── correction/             4단계 반사광 보정 — 분류와 복원
│   ├── mirror_model.py         광선–구 교점, 3분류(전방 정상/표면/반사 오류)        §4.5–4.6, §6.11
│   ├── householder.py          빔별 Householder 반사 복원 P = M + H(P' − M)      §4.7, §6.12–6.13
│   └── plane_baseline.py       평면 거울 복원 (비교 대상 B2)                      §8.4
├── pipeline.py             전체 흐름 — 조건부 다중 시점과 판정 연쇄                §6, §6.6
│
├── sensor/                 [시뮬레이터] Ouster OS1-32 Rev6 빔 기하                §4.1, §7.2
├── scene/                  [시뮬레이터] 장면 요소, 실험 장면, 곰돌이 인형           §7.3
├── sim/                    [시뮬레이터] 광선 추적(L1), 귀환 모델(L2), 빔 폭(L3), 여러 번 촬영(capture)  §7.4–7.6
├── evaluation/             [평가] 정답 대비 지표                                  §8.3
└── geometry.py             [공용 수학] 반사, Householder 행렬, 회전
```

판정 연쇄(`pipeline.py`)의 결과 상태:

| 상태 | 뜻 | 점 처리 |
|---|---|---|
| `restored` | 모든 판정 통과 | 대상 시점의 반사 오류점 복원 |
| `insufficient` | 시점을 모두 써도 충분성 규칙 미달 | 구면 근처 빔 보류 |
| `not_curved` | 곡률 검정 미달(z < 5) | 구면 근처 빔 보류 |
| `no_rim` | 반사 영역(테두리) 미확정 | 구면 근처 빔 보류 |
| `undecided` | 판별에 쓸 먼 귀환 부족 | 구면 근처 빔 보류 |
| `rejected` | 거울이 아님(투명면 등) | 그대로 둠 |
| `no_sphere` | 구면 후보 없음 | 그대로 둠 |

그 밖의 폴더:

```
experiments/    논문의 실험 E0–E5와 시뮬레이터 검증. 실험마다 run_* → analyse_* → plot_* 순서
tests/          자동 시험 (pytest). 단계별 시험과 시뮬레이터 검증 V1–V4
examples/       빠른 시작 예제
tools/viewer/            3D 시각화 뷰어 (HTML 한 파일 생성)
tools/depth_pointcloud/  곰 인형 사진+깊이맵 → 포인트 클라우드 (곰 인형 모델 참고용)
tools/md2pdf/            설계서 PDF 변환
docs/                    연구 설계서 (research_design.md, .pdf)
```

## 실험 재현

모든 실험은 저장소 최상위에서 실행한다. 결과는 각 폴더의 `results/`에 JSON으로 저장되고, 표와 그림은 그 JSON에서 만든다. 난수 시드는 스크립트에 고정되어 있다.

| 실험 | 내용 | 실행 |
|---|---|---|
| V1–V4 | 시뮬레이터 검증(기하, 잡음, 검출 확률, 평면 거울) | `pytest tests/test_v1_geometry.py tests/test_v2_v4_returns.py`, `python experiments/m2_simulator_validation/run_validation.py` |
| E0 | 기준 문서 참고 수치 재현 | `python experiments/e0_reference_reproduction/run_e0.py` |
| E1 | 정답 구면을 준 복원식 검증 | `python experiments/e1_known_sphere/run_e1.py` |
| E2 | 단일 시점 구면 추정과 비교 대상 | `run_e2.py` → `plot_e2.py` (`experiments/e2_single_view/`) |
| E3 | 정보 충분성과 조건부 다중 시점 | `run_e3.py` → `analyse_e3.py` → `plot_e3.py` (`experiments/e3_multiview/`) |
| E4 | 반사 영역 추정, 대조 장면, 판정 연쇄 | `run_region.py` → `analyse_region.py` → `run_e4.py` → `analyse_e4.py` → `plot_e4.py` (`experiments/e4_detection/`) |
| E5 | 빔 폭(L3)의 영향 | `run_beam.py` → `analyse_beam.py` → `diagnose_beam.py` → `plot_beam.py` (`experiments/e5_beam_width/`) |
| 사전 분석 | 피팅 편향, 오차 전파 | `experiments/preanalysis/` |

각 실험의 조건, 결과 표, 해석은 실험 폴더의 `README.md`와 설계서 §8.6에 있다. E3–E5는 다중 프로세스로 실행되며 수십 분이 걸린다.

## 시험

```
pytest
```

| 파일 | 대상 |
|---|---|
| `test_v1_geometry.py` | V1: 기하 단위 시험, 설계서 §4.9 수치 예제, 복원식 |
| `test_v2_v4_returns.py` | V2–V4: 귀환 모델, 검출, 이중 귀환 합성 |
| `test_estimation.py` | 1–2단계: 이중 귀환 분리, DBSCAN, RANSAC, 구면 추정 |
| `test_sufficiency.py` | 2단계: 정보 충분성 지표 |
| `test_detection_and_pipeline.py` | 3단계와 전체 흐름: 테두리, 대조 장면, 판별, 판정 연쇄 |
| `test_sim_beam_footprint.py` | 시뮬레이터: 빔 폭 모델(L3), 곰돌이 인형 |
| `test_capture.py` | 시뮬레이터: 여러 번 촬영(시점 배치, 반복 프레임) |
| `test_clustering.py` | 2단계: DBSCAN 구현이 기준 구현과 같은 군집을 내는지 |
| `test_edge_filter.py` | 2단계: 테두리 빔 필터(발자국 각지름, 침식, 주기 경계) |

## 3D 뷰어

```
python tools/viewer/build_viewer.py
```

`tools/viewer/cmlr_viewer.html` 한 파일이 만들어지고(약 10 MB, 저장소에는 포함하지 않음), 브라우저에서 바로 열린다. 사용법은 [`tools/viewer/README.md`](tools/viewer/README.md).

## 코드 구성 원칙

- **방법과 시뮬레이터 분리**: `preprocessing`–`correction`과 `pipeline.py`는 센서가 실제로 주는 값(빔 원점·방향, 거리, 신호)만 읽는다. 정답(`gt_*`)은 `evaluation`과 실험 스크립트에서만 쓴다.
- **임계값의 출처를 코드에 기록**: 사전에 고정한 값은 근거와 함께 `PipelineParams`·`RegionParams`에, 기준 설정용 데이터에서 정한 값은 그 실험 이름과 함께 적었다(예: `E3_RULE`).
- **재현성**: 시드 고정, 결과 JSON에 실행 환경과 파라미터 기록. 구조 정리 전후의 출력이 비트 단위로 같음을 확인했다(아래 기록).
- 공개 연구 코드 체크리스트(Papers with Code, "Tips for Publishing Research Code")의 항목인 의존성 명시, 실험 코드, 결과 재현 명령, 결과 표를 README에 둔다.

## 변경 기록

- 0.2.0 (2026-12-17): 알고리즘 코드를 역할별 패키지로 재구성(`algo/` → `preprocessing/`, `estimation/`, `detection/`, `correction/`, `pipeline.py`; `eval/` → `evaluation/`). 수식과 계산 순서는 바꾸지 않았고, 거울·투명 덮개·평판 유리 장면 다섯 조건에서 모든 중간 출력이 이전 버전과 비트 단위로 같다.

## 저장소에 포함하지 않은 것

- 명령으로 다시 만들 수 있는 큰 출력: 3D 뷰어 HTML(`python tools/viewer/build_viewer.py`), 포인트 클라우드(`tools/depth_pointcloud/README.md`).
- 일부 실험의 콘솔 실행 로그. 결과 수치는 모두 각 실험의 `results/*.json`에 있고, `analyse_*`·`plot_*` 스크립트로 표와 그림을 다시 만든다.
- 연구 설계서 외의 보고서·설명 자료.

## 라이선스

코드와 문서는 [MIT 라이선스](LICENSE)를 따른다. `tools/viewer/vendor/`의 three.js는 그 자체의 MIT 라이선스(`LICENSE_three.js.txt`)를 따른다.
