"""빔마다의 하우스홀더 반사로 반사 오류점을 복원한다(설계서 §4.7, §6.12–6.13).

거울 캡의 반사 지점 M(법선 n)에 도달한 뒤 그 너머에서 귀환한 빔에 대해

    P = M + (rho - t1) r = M + H (P' - M),   r = d - 2 (d·n) n,   H = I - 2 n n^T

이다. 여기서 P' = S + rho d는 측정된 반사 오류점이다. 모든 빔은 자기 반사 지점의 접평면을
쓴다. 평면 거울이라면 전체에 하나의 H를 쓴다(``plane_baseline.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import reflect
from ..preprocessing import Observations
from .mirror_model import PointClass, SphereModel, classify_by_range, ray_sphere_front


@dataclass
class RecoveryResult:
    """빔마다 거리 하나에 대한 분류·복원 결과. 배열의 앞쪽 형태는 입력 ``rho`` 와 같다."""

    point: np.ndarray  # 출력 위치 [m]: GHOST는 복원점, 나머지는 측정점 그대로
    cls: np.ndarray  # 빔마다의 PointClass
    held: np.ndarray  # 구면과는 만나지만 반사 영역이 확인되지 않은 빔(§6.13)
    t1: np.ndarray  # 센서–거울 거리 [m] (교점 없음: NaN)
    mirror_point: np.ndarray  # 반사 지점 M
    normal: np.ndarray  # M에서의 법선 n
    reflected_dir: np.ndarray  # M에서의 반사 방향 r


def recover_sphere(S: np.ndarray, d: np.ndarray, rho: np.ndarray, model: SphereModel,
                   eps_r: float = 0.05, region_mask: np.ndarray | None = None) -> RecoveryResult:
    """빔마다 측정 거리 하나를 3분류하고 반사 오류점을 복원한다.

    인자:
        S, d: (N, 3) 빔 원점 [m]과 단위 방향벡터. rho: (N,) 측정 거리 [m] (귀환 없음: NaN).
        eps_r: 3분류의 거리 허용 오차 [m] (설계서 §6.11).
        region_mask: 반사 영역을 빔마다 주는 경우(예: 실험 E2–E3의 정답 영역) 모델의 테두리
            검사 대신 쓰는 (N,) 불리언 배열. 영역 안이지만 광선이 추정 구면을 비껴가는 빔은
            보류한다(§6.13).
    """
    S = np.asarray(S, float)
    d = np.asarray(d, float)
    rho = np.asarray(rho, float)
    # 1) 광선과 구면의 앞쪽 교점 M, 법선 n (설계서 §4.5–4.6)
    t1, M, n = ray_sphere_front(S, d, model.center, model.radius)
    front = np.isfinite(t1) & (np.sum(d * n, axis=-1) < 0.0)  # 앞쪽 반사면(d·n < 0)에 닿는 빔
    # 2) 실제 반사 영역 안인지 확인
    if region_mask is not None:
        region_mask = np.asarray(region_mask, bool)
        region = front & region_mask
        held = region_mask & ~front & np.isfinite(rho)
    else:
        # 교점이 없는 빔(M = NaN)은 0으로 바꿔 영역 검사에 넘긴다(front로 어차피 제외됨)
        region = front & model.in_region(np.where(front[..., None], M, 0.0))
        # 반사 영역을 모를 때만 보류한다(§6.13). 영역을 알면 캡 밖에서 구면과 만나는 빔은
        # 단순히 NOT_APPLICABLE(해당 없음)이다.
        held = front & ~region & np.isfinite(rho) & (not model.has_region)

    # 3) 영역 안의 빔만 측정 거리로 3분류(영역 밖은 t1 = NaN → NOT_APPLICABLE)
    cls = classify_by_range(rho, np.where(region, t1, np.nan), eps_r)
    # 4) 반사 오류점만 P = M + (ρ − t1) r 로 옮긴다(= M + H(P′ − M), 설계서 §4.7)
    r = reflect(d, n)
    P = S + rho[..., None] * d  # 측정점 P′. 반사 오류점은 아래에서 복원점으로 바꾼다
    ghost = cls == PointClass.GHOST
    P[ghost] = (M + (rho - t1)[..., None] * r)[ghost]
    return RecoveryResult(point=P, cls=cls, held=held, t1=t1, mirror_point=M, normal=n, reflected_dir=r)


@dataclass
class Recovery:
    """관측 집합의 모든 빔에 대해 두 귀환(가까운 귀환, 먼 귀환)을 처리한 결과."""

    cls: np.ndarray  # (2, N) 귀환마다의 PointClass
    point: np.ndarray  # (2, N, 3) 출력 위치 [m] (반사 오류점은 복원점)
    held: np.ndarray  # (2, N) 보류 여부


def recover_observations(obs: Observations, model: SphereModel, region_mask: np.ndarray | None,
                         eps_r: float) -> Recovery:
    """:func:`recover_sphere` 를 모든 빔의 가까운 귀환과 먼 귀환에 각각 적용한다."""
    cls, pts, held = [], [], []
    for k in range(2):  # k = 0: 가까운 귀환, 1: 먼 귀환
        r = recover_sphere(obs.S, obs.d, obs.rho[k], model, eps_r, region_mask)
        cls.append(r.cls)
        pts.append(r.point)
        held.append(r.held)
    return Recovery(np.array(cls), np.array(pts), np.array(held))


__all__ = ["RecoveryResult", "Recovery", "recover_sphere", "recover_observations"]
