"""여러 번 촬영: 센서 자세(시점) 여러 개 × 시점마다 반복 프레임.

한 번의 "촬영 세션"은 시점 목록과 시점마다 찍을 프레임 수로 정해진다. 광선 추적(기하)은 시점마다
한 번만 하고, 귀환 합성(검출·잡음)은 프레임마다 새로 한다. 같은 자리에서 반복 촬영하면 잡음만
다른 프레임이 나온다(설계서 §5.3, §7.5).

    poses = orbit_poses(pivot=mirror.apex, angles_deg=(0, 20, -20, 30, -30))
    session = capture(scene, poses, frames_per_view=5, model=ReturnModel("B"), rng=rng)
    session.frames_by_view          # cmlr.pipeline.process 입력
    session.observations(n_views=2) # 앞의 두 시점만 쌓은 관측값

시점 배치 도우미:

* :func:`orbit_poses` — 대상(예: 거울 꼭짓점)을 지나는 수직축 둘레로 센서를 돌린다. 센서는 같은
  높이를 유지하고 같은 각도만큼 몸을 돌려 대상을 계속 향한다(실험 E3–E5의 시점 배치).
* :func:`line_poses` — 방향을 유지한 채 일정 간격으로 평행이동한다(예: 측면으로 걸어가며 촬영).
* :func:`look_at_pose` — 임의 위치에서 대상 점을 향하는 수평 자세.

난수는 시점 0의 프레임 0, 1, …, 시점 1의 프레임 0, … 순서로 쓴다. 기존 실험 스크립트의 루프와
같은 순서이므로, 같은 ``rng``를 주면 같은 프레임이 나온다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..geometry import rotation_z
from ..scene.primitives import MirrorPart, Scene
from ..sensor.ouster_model import OusterOS1, Pose
from .beam import BeamFootprint, compose_footprint, trace_footprint
from .raytrace import TraceResult, trace
from .returns import ReturnModel, compose_returns

PHYSICS = ("L2", "L3")  # L2: 폭 없는 광선, L3: 유한한 빔 단면(cmlr.sim.beam)


# ---- 시점 배치 -----------------------------------------------------------------------------

def orbit_poses(pivot: np.ndarray, angles_deg: Sequence[float], start: Pose = Pose()) -> list[Pose]:
    """``start`` 자세를 ``pivot``을 지나는 수직축(z축) 둘레로 각도마다 돌린 자세 목록.

    회전축은 ``pivot``의 수평 위치(x, y)를 지나며, ``pivot``의 높이는 쓰지 않는다. 위치와 방향이
    함께 돌기 때문에 처음에 대상을 향하던 센서는 계속 대상을 향한다. 각도 0은 ``start`` 그대로이다.
    """
    p = np.array([pivot[0], pivot[1], 0.0])
    Q0, S0 = np.asarray(start.Q, float), np.asarray(start.S, float)
    out = []
    for a in angles_deg:
        Qz = rotation_z(np.radians(a))
        out.append(Pose(Q=Qz @ Q0, S=p + Qz @ (S0 - p)))
    return out


def line_poses(start: Pose, step: np.ndarray, n: int) -> list[Pose]:
    """``start``에서 ``step``[m]씩 ``n``번 평행이동한 자세 목록(처음 자세 포함, 방향은 그대로)."""
    step = np.asarray(step, float)
    return [Pose(Q=np.asarray(start.Q, float), S=np.asarray(start.S, float) + i * step) for i in range(n)]


def look_at_pose(position: np.ndarray, target: np.ndarray) -> Pose:
    """``position``에 놓인 센서가 ``target``의 수평 방향을 바라보는 자세(센서 x축 = 정면, z축 = 위).

    고개를 들거나 숙이지 않는다(OS1의 수직 시야 ±22.5°가 높이 차를 담는다고 본다).
    """
    v = np.asarray(target, float) - np.asarray(position, float)
    yaw = np.arctan2(v[1], v[0])
    return Pose(Q=rotation_z(yaw), S=np.asarray(position, float))


# ---- 촬영 결과 -----------------------------------------------------------------------------

@dataclass
class CaptureSession:
    """여러 번 촬영한 결과. 프레임은 촬영 순서(시점 0의 프레임들, 시점 1의 프레임들, …)로 놓인다.

    ``traces``는 시점마다의 기하 추적 결과이다(L3에서는 빔 중심 광선의 추적). 정답 영역을 만들거나
    그림을 그릴 때 쓰며, 알고리즘에는 주지 않는다.
    """

    poses: list  # 시점별 센서 자세 (Pose)
    frames: list  # 촬영 순서의 DualReturnFrame (L3면 FootprintFrame)
    view_ids: np.ndarray  # (n_frames,) 각 프레임의 시점 번호
    frame_ids: np.ndarray  # (n_frames,) 시점 안에서의 반복 번호 0, 1, …
    traces: list = field(default_factory=list)  # 시점별 TraceResult
    physics: str = "L2"

    @property
    def n_views(self) -> int:
        return len(self.poses)

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    def frames_of(self, view: int) -> list:
        """시점 ``view``에서 찍은 프레임들(촬영 순서)."""
        return [f for f, v in zip(self.frames, self.view_ids) if v == view]

    @property
    def frames_by_view(self) -> list:
        """시점마다 프레임 리스트 하나. :func:`cmlr.pipeline.process`의 입력 형식."""
        return [self.frames_of(v) for v in range(self.n_views)]

    def observations(self, n_views: int | None = None, views: Sequence[int] | None = None):
        """프레임을 쌓은 관측값(:class:`cmlr.preprocessing.Observations`).

        ``n_views``를 주면 앞의 그 수만큼의 시점, ``views``를 주면 그 시점들만 쓴다(둘 다 없으면 전체).
        """
        from ..preprocessing import Observations  # 시뮬레이터가 전처리에 기대지 않도록 늦게 가져온다

        if views is None:
            views = range(self.n_views if n_views is None else n_views)
        keep = set(int(v) for v in views)
        idx = [i for i, v in enumerate(self.view_ids) if int(v) in keep]
        return Observations.from_frames([self.frames[i] for i in idx], views=[int(self.view_ids[i]) for i in idx])

    def region(self, view: int, obj_index: int, part: MirrorPart | None = MirrorPart.FRONT) -> np.ndarray:
        """시점 ``view``에서 빔 중심이 처음 맞은 곳이 물체 ``obj_index``(의 ``part``)인 빔, (H·W,) bool.

        거울 앞면을 정답 반사 영역으로 쓸 때: ``session.region(0, scene.objects.index(mirror))``.
        ``part=None``이면 부위를 가리지 않는다.
        """
        tr = self.traces[view]
        m = np.asarray(tr.obj1) == obj_index
        if part is not None:
            m &= np.asarray(tr.part1) == part
        return m.reshape(-1)


# ---- 촬영 ---------------------------------------------------------------------------------

def trace_views(scene: Scene, poses: Sequence[Pose], lidar: OusterOS1 | None = None) -> list[TraceResult]:
    """시점마다 폭 없는 광선 추적을 한 번씩 한다(L2). 여러 촬영 세션이 같은 기하를 쓸 때 미리 계산해
    :func:`capture`의 ``traces``로 넘기면 다시 추적하지 않는다."""
    lidar = lidar or OusterOS1()
    return [trace(scene, lidar.rays(p)) for p in poses]


def capture(scene: Scene, poses: Sequence[Pose], frames_per_view: int | Sequence[int] = 1,
            model: ReturnModel = ReturnModel(), rng: np.random.Generator | None = None,
            physics: str = "L2", lidar: OusterOS1 | None = None,
            traces: Sequence[TraceResult] | None = None,
            footprint: BeamFootprint = BeamFootprint()) -> CaptureSession:
    """시점마다 ``frames_per_view``번 촬영한다.

    인자:
        poses: 센서 자세 목록. :func:`orbit_poses`, :func:`line_poses`, :func:`look_at_pose`로 만들 수 있다.
        frames_per_view: 시점마다 반복 촬영 횟수(정수 하나, 또는 시점별 목록).
        model: 거울 표면 귀환 모델 등 귀환 설정(A/B).
        rng: 난수 생성기. 같은 생성기 상태면 같은 결과가 나온다.
        physics: "L2"(폭 없는 광선) 또는 "L3"(빔 단면 하위 광선 24개, 느리고 메모리를 많이 씀).
        traces: L2에서 미리 계산한 시점별 추적 결과(:func:`trace_views`). 없으면 여기서 추적한다.
        footprint: L3의 빔 단면 모델.
    반환:
        :class:`CaptureSession`
    """
    if physics not in PHYSICS:
        raise ValueError(f"physics must be one of {PHYSICS}, got {physics!r}")
    if traces is not None and physics != "L2":
        raise ValueError("precomputed traces are only supported for L2")
    poses = list(poses)
    counts = [int(frames_per_view)] * len(poses) if np.isscalar(frames_per_view) else [int(c) for c in frames_per_view]
    if len(counts) != len(poses):
        raise ValueError(f"frames_per_view has {len(counts)} entries for {len(poses)} poses")
    if traces is not None and len(traces) != len(poses):
        raise ValueError(f"traces has {len(traces)} entries for {len(poses)} poses")
    lidar = lidar or OusterOS1()
    rng = rng if rng is not None else np.random.default_rng()

    frames, view_ids, frame_ids, centre = [], [], [], []
    for v, (pose, n) in enumerate(zip(poses, counts)):
        if physics == "L3":
            # 하위 광선 추적은 크므로 한 시점 것만 메모리에 둔다
            ft = trace_footprint(scene, lidar, pose, footprint)
            tr = ft.center
            for _ in range(n):
                frames.append(compose_footprint(scene, ft, model, rng, lidar))
            del ft
        else:
            tr = traces[v] if traces is not None else trace(scene, lidar.rays(pose))
            for _ in range(n):
                frames.append(compose_returns(scene, tr, model, rng, lidar))
        view_ids += [v] * n
        frame_ids += list(range(n))
        centre.append(tr)
    return CaptureSession(poses=poses, frames=frames, view_ids=np.array(view_ids, int),
                          frame_ids=np.array(frame_ids, int), traces=centre, physics=physics)
