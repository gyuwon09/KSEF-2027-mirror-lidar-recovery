"""빠른 시작: 볼록거울 장면 하나를 시뮬레이션하고, 그 위에서 전체 방법을 실행한다.

    python examples/quickstart.py

1. 시뮬레이션: 구면 볼록거울(R = 1 m)이 있는 방을 가상의 Ouster OS1-32로 세 시점
   (0°, +20°, -20°)에서 시점마다 5프레임씩 스캔한다.
2. 방법: ``cmlr.pipeline.process`` 가 구면을 추정하고, 추정의 정보가 충분한지 확인하고,
   반사 영역(테두리)을 찾고, 거울이 맞는지 판별한 뒤, 첫 번째 시점의 반사 오류점을 복원한다.
3. 평가: 복원점을 시뮬레이터의 정답(실제 물체 위치)과 비교한다.

출력 예: 상태(status), 사용한 시점 수, 추정 반경과 중심 오차, 반사 오류점 수와 복원 오차.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# 설치하지 않고도 실행되도록 저장소의 src/ 폴더를 모듈 검색 경로 앞에 넣는다
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cmlr.correction import PointClass  # noqa: E402
from cmlr.pipeline import process  # noqa: E402
from cmlr.scene.presets import e1_scene  # noqa: E402
from cmlr.sim import ReturnModel, ReturnType, capture, orbit_poses  # noqa: E402

# 시점 0이 보정 대상이고, +20°/-20° 시점은 구면 추정의 정보가 부족할 때만 차례로 더해진다
VIEWS_DEG = (0.0, 20.0, -20.0)
# 정지한 센서의 반복 프레임: 같은 빔을 다시 측정해 거리 잡음을 평균하는 효과
FRAMES_PER_VIEW = 5


def main() -> None:
    # 1. 시뮬레이션 -------------------------------------------------------------------------------
    # 방 + 구면 볼록거울(R = 1 m, 센서 앞 4 m). mirror에는 정답 중심·반경·꼭짓점이 들어 있다
    scene, mirror = e1_scene(radius=1.0)
    # 센서 자세: 원점의 센서를 거울 꼭짓점을 지나는 수직축 둘레로 0°, +20°, -20° 돌린다.
    # 센서는 같은 높이에서 거울 주위를 돌고, 몸도 같은 각도만큼 돌아 거울을 계속 향한다
    poses = orbit_poses(mirror.apex, VIEWS_DEG)
    # 여러 번 촬영: 광선 추적(기하)은 시점마다 한 번, 귀환 생성(잡음 포함)은 프레임마다 따로 한다.
    # 귀환 모델 B: 거울 표면 전체에서 약한 난반사 귀환이 나온다(설계서 §7.4)
    session = capture(scene, poses, FRAMES_PER_VIEW, ReturnModel("B"), np.random.default_rng(0))
    frames_by_view = session.frames_by_view  # 시점마다 프레임 리스트

    # 2. 방법 ------------------------------------------------------------------------------------
    # 알고리즘은 측정값(빔 원점, 방향, 측정 거리)과 센서 자세만 쓰고 정답은 쓰지 않는다
    result = process(frames_by_view, seed=0)
    C, R = result.sphere  # 빔 거리 잔차 MLE로 추정한 구 중심 [m]과 반경 [m]
    print(f"status            : {result.status} (views used: {result.k_used})")
    print(f"estimated sphere  : R = {R:.3f} m (true {mirror.radius:.3f} m), "
          f"centre error {100 * np.linalg.norm(C - mirror.center):.1f} cm")

    # 3. 정답과 비교한 평가 ------------------------------------------------------------------------
    # 대상 시점(시점 0)의 프레임들을 (2, N) 형태로 이어 붙인다. 2 = (가까운 귀환, 먼 귀환)
    target = frames_by_view[0]
    gt_type = np.concatenate([f.gt_type.reshape(2, -1) for f in target], axis=1)  # (2, N) 귀환 종류 정답
    gt_point = np.concatenate([f.gt_point.reshape(2, -1, 3) for f in target], axis=1)  # (2, N, 3) 실제 물체 위치
    valid = np.isfinite(result.point[..., 0])  # 귀환이 있는 칸
    ghost = (gt_type == ReturnType.GHOST) & valid  # 정답 반사 오류점
    restored = (result.cls == PointClass.GHOST) & valid  # 방법이 반사 오류점으로 보고 옮긴 점
    err = np.linalg.norm(result.point - gt_point, axis=-1)  # 출력 위치와 정답 사이 거리 [m]
    # 옮겨진 정상점(restored & ~ghost)은 오검출이다
    print(f"ghost points      : {ghost.sum()} true, {(restored & ghost).sum()} restored, "
          f"{(restored & ~ghost).sum()} normal points moved")
    # 복원 전 오차는 측정점 P′와 실제 위치 P의 거리이다
    print(f"restoration error : median {100 * np.median(err[restored & ghost]):.1f} cm "
          f"(before: {100 * np.median(np.linalg.norm(frames_to_points(target) - gt_point, axis=-1)[ghost]):.0f} cm)")


def frames_to_points(frames) -> np.ndarray:
    """두 귀환의 측정점 P' = S + rho d 를 (2, N, 3) 형태로 반환한다."""
    S = np.concatenate([f.origins.reshape(-1, 3) for f in frames])  # (N, 3) 빔 원점 [m]
    d = np.concatenate([f.dirs.reshape(-1, 3) for f in frames])  # (N, 3) 단위 방향벡터
    rho = np.concatenate([f.path_length().reshape(2, -1) for f in frames], axis=1)  # (2, N) 측정 거리 [m]
    return S[None] + rho[..., None] * d[None]


if __name__ == "__main__":
    main()
