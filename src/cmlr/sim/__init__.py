"""LiDAR 시뮬레이터 패키지.

* :mod:`.raytrace` — 정반사 1회를 포함한 기하 광선 추적(충실도 L1)
* :mod:`.returns` — 신호 모델, 검출, Dual Return 프레임 합성(충실도 L2)
* :mod:`.beam` — 유한한 빔 단면과 파형 Dual Return(충실도 L3). 이 패키지에서
  다시 내보내지 않으므로 ``cmlr.sim.beam``에서 직접 가져온다.
* :mod:`.capture` — 여러 번 촬영: 시점 여러 개 × 시점마다 반복 프레임(L2/L3), 시점 배치 도우미
"""

from .raytrace import RayKind, TraceResult, trace
from .returns import (
    DetectionCalibration,
    DualReturnFrame,
    ReturnModel,
    ReturnType,
    compose_returns,
    divergence_factor,
)
from .capture import CaptureSession, capture, line_poses, look_at_pose, orbit_poses, trace_views

__all__ = [
    "RayKind", "TraceResult", "trace",
    "DetectionCalibration", "DualReturnFrame", "ReturnModel", "ReturnType", "compose_returns",
    "divergence_factor",
    "CaptureSession", "capture", "line_poses", "look_at_pose", "orbit_poses", "trace_views",
]
