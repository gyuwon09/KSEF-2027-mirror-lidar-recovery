"""정반사 1회를 포함한 기하 광선 추적(충실도 L1, 설계서 §7).

추적기는 빔마다 평가에 필요한 정답 정보(설계서 §7.7)를 기록한다. 빔이 무엇에 맞았는지,
반사 지점 M과 법선 n, 반사 뒤에 도달한 실제 물체 위치 P, 편도 경로 길이
ρ = t1 + t2(설계서 §4.2)이다. 검출, 잡음, Dual Return 합성은 마일스톤 M2에서
추가하며(:mod:`cmlr.sim.returns`), 여기서는 모든 기하학적 귀환을 이상적으로 보고한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from ..geometry import reflect
from ..scene.primitives import TRANSMISSIVE_PARTS, MirrorPart, Scene
from ..sensor.ouster_model import RayBundle


class RayKind(IntEnum):
    """빔 하나가 장면에서 겪은 경로의 종류."""

    NONE = 0  # 빔이 아무것도 맞히지 않음
    DIRECT = 1  # 처음 맞은 면이 확산 반사면(거울 뒷면·프레임 포함)
    MIRROR_OBJECT = 2  # 거울 앞면에서 반사된 뒤 확산 반사 물체에 도달 -> 반사 오류점 P′
    MIRROR_NONE = 3  # 거울 앞면에서 반사되었으나 반사 광선이 장면 밖으로 나감
    MULTI_BOUNCE = 4  # 반사 광선이 다시 거울 앞면에 맞음(다중 반사, 가정 A3에 따라 제외)
    TRANSMIT_OBJECT = 5  # 투과면(유리, 나뭇잎)을 지나 바로 뒤의 물체에 도달
    TRANSMIT_NONE = 6  # 투과면 뒤에 아무것도 없음


@dataclass
class TraceResult:
    """빔별 정답 정보. 모든 배열은 거리 영상 모양 (H, W, ...)이다."""

    origins: np.ndarray  # (H, W, 3) 빔 원점(월드 좌표) [m]
    dirs: np.ndarray  # (H, W, 3) 빔 단위 방향벡터(월드 좌표)
    range_offset: float  # 센서가 모든 보고 거리에 더하는 |n|(라이다 원점–빔 원점 거리) [m]
    kind: np.ndarray  # (H, W) RayKind
    t1: np.ndarray  # (H, W) 빔 원점에서 첫 교점까지 거리 [m] (교점 없으면 NaN)
    obj1: np.ndarray  # (H, W) 처음 맞은 물체의 인덱스(없으면 -1)
    part1: np.ndarray  # (H, W) 첫 교점의 MirrorPart
    normal1: np.ndarray  # (H, W, 3) 첫 교점의 단위 법선(빔 쪽을 향함)
    t2: np.ndarray  # (H, W) 반사 지점(또는 투과점)에서 물체까지 거리 [m] (반사·투과가 없으면 NaN)
    obj2: np.ndarray  # (H, W) 반사·투과 뒤 도달한 물체의 인덱스(없으면 -1)
    part2: np.ndarray  # (H, W) 두 번째 교점의 MirrorPart
    normal2: np.ndarray  # (H, W, 3) 두 번째 교점의 단위 법선(반사 광선 쪽을 향함)
    refl_dir: np.ndarray  # (H, W, 3) 거울에서의 반사 방향 r. 투과면이면 d, 그 밖에는 NaN
    true_point: np.ndarray  # (H, W, 3) 빔의 가장 먼 귀환이 물리적으로 나온 위치(반사 빔이면 P)

    @property
    def shape(self) -> tuple[int, int]:
        """거리 영상 크기 (H, W)."""
        return self.kind.shape

    @property
    def first_point(self) -> np.ndarray:
        """첫 교점 위치. 거울 빔에서는 반사 지점 M이다."""
        return self.origins + self.t1[..., None] * self.dirs

    @property
    def path_length(self) -> np.ndarray:
        """빔 원점에서 잰 물체 귀환의 편도 경로 길이 ρ.

        DIRECT: t1. MIRROR_OBJECT / TRANSMIT_OBJECT: t1 + t2. MIRROR_NONE / MULTI_BOUNCE / NONE: NaN.
        이상적인 정반사 거울은 스스로는 아무것도 되돌려 보내지 않는다. 약한 거울 표면 귀환이
        있는지는 귀환 모델(M2)이 정한다.
        """
        two = (self.kind == RayKind.MIRROR_OBJECT) | (self.kind == RayKind.TRANSMIT_OBJECT)
        return np.where(two, self.t1 + self.t2,
                        np.where(self.kind == RayKind.DIRECT, self.t1, np.nan))

    @property
    def reported_range(self) -> np.ndarray:
        """먼 귀환에 대해 센서가 보고할 측정 거리(경로 길이 + |n|)."""
        return self.path_length + self.range_offset

    @property
    def measured_point(self) -> np.ndarray:
        """센서가 먼 귀환에 대해 기록하는 점 P′ = S + ρ d. 거울 빔에서는 반사 오류점이다."""
        return self.origins + self.path_length[..., None] * self.dirs

    @property
    def ghost_mask(self) -> np.ndarray:
        """반사 오류점을 만드는 빔(MIRROR_OBJECT)의 (H, W) 마스크."""
        return self.kind == RayKind.MIRROR_OBJECT


def trace(scene: Scene, bundle: RayBundle, eps: float = 1e-7) -> TraceResult:
    """한 프레임의 빔을 ``scene``에서 추적한다. 거울 반사는 최대 1회만 따라간다.

    인자:
        eps: 교점으로 인정하는 최소 광선 매개변수 [m]. 출발점 자체와의 교점(자기 교차)을 거른다.
    """
    # 거리 영상 (H, W)를 빔 N = H·W개의 1차원 배열로 펼쳐 한꺼번에 계산한다.
    H, W = bundle.shape
    o = bundle.origins.reshape(-1, 3)  # (N, 3) 광선 원점 [m]
    d = bundle.dirs.reshape(-1, 3)  # (N, 3) 단위 방향벡터
    N = len(o)

    # 1) 첫 교점: 모든 빔을 일단 직접 귀환(DIRECT)으로 두고, 거울 앞면에 맞은 빔만 따로 고른다.
    t1, obj1, part1, n1 = scene.first_hit(o, d, eps)
    hit = obj1 >= 0
    t1 = np.where(hit, t1, np.nan)

    kind = np.where(hit, RayKind.DIRECT, RayKind.NONE).astype(int)
    mirror = hit & (part1 == MirrorPart.FRONT)

    # 두 번째 구간(반사·투과 뒤)의 기본값: 없음(NaN, -1)
    t2 = np.full(N, np.nan)
    obj2 = np.full(N, -1)
    part2 = np.zeros(N, int)
    n2 = np.full((N, 3), np.nan)
    r = np.full((N, 3), np.nan)
    true_point = o + np.nan_to_num(t1)[:, None] * d
    true_point[~hit] = np.nan

    # 2) 거울 앞면에 맞은 빔: M에서 하우스홀더 반사 r = (I - 2nnᵀ) d 후 다시 추적한다.
    if mirror.any():
        M = o[mirror] + t1[mirror, None] * d[mirror]  # 반사 지점 M
        n = n1[mirror]
        rm = reflect(d[mirror], n)
        # M에서 바로 출발한다. 자기 교차(t ≈ 0)는 eps로 걸러진다.
        tt, oo, pp, nn = scene.first_hit(M, rm, eps)
        got = oo >= 0
        # 반사 광선이 또 거울 앞면에 맞으면 다중 반사로 분류하고 더 따라가지 않는다(가정 A3).
        k = np.where(~got, RayKind.MIRROR_NONE,
                     np.where(pp == MirrorPart.FRONT, RayKind.MULTI_BOUNCE, RayKind.MIRROR_OBJECT))
        idx = np.flatnonzero(mirror)
        kind[idx] = k
        r[idx] = rm
        t2[idx] = np.where(got, tt, np.nan)
        obj2[idx] = np.where(got, oo, -1)
        part2[idx] = pp
        n2[idx] = np.where(got[:, None], nn, np.nan)
        tp = M + np.where(got, tt, np.nan)[:, None] * rm  # 실제 물체 위치 P = M + t2 r
        true_point[idx] = tp

    # 3) 처음 맞은 면이 투과면(유리, 나뭇잎)이면 빔이 방향을 바꾸지 않고 그대로 진행한다(대조 장면, E4).
    # 그 뒤에 맞은 물체를 마지막 교점으로 본다(빔 하나당 투과면은 최대 하나).
    transm = hit & np.isin(part1, [int(p) for p in TRANSMISSIVE_PARTS])
    if transm.any():
        P1 = o[transm] + t1[transm, None] * d[transm]  # 투과점
        tt, oo, pp, nn = scene.first_hit(P1, d[transm], eps)
        got = oo >= 0
        idx = np.flatnonzero(transm)
        kind[idx] = np.where(got, RayKind.TRANSMIT_OBJECT, RayKind.TRANSMIT_NONE)
        r[idx] = d[transm]
        t2[idx] = np.where(got, tt, np.nan)
        obj2[idx] = np.where(got, oo, -1)
        part2[idx] = pp
        n2[idx] = np.where(got[:, None], nn, np.nan)
        true_point[idx] = P1 + np.where(got, tt, np.nan)[:, None] * d[transm]

    # 4) 1차원 빔 배열을 거리 영상 모양 (H, W, ...)으로 되돌린다.
    def img(a):
        return a.reshape((H, W) + a.shape[1:])

    return TraceResult(
        origins=bundle.origins, dirs=bundle.dirs, range_offset=bundle.range_offset,
        kind=img(kind), t1=img(t1), obj1=img(obj1), part1=img(part1), normal1=img(n1),
        t2=img(t2), obj2=img(obj2), part2=img(part2), normal2=img(n2), refl_dir=img(r), true_point=img(true_point),
    )
