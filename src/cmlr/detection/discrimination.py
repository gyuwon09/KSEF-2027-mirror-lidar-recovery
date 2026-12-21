"""거울과 투과 물체의 판별, 설계서 §6.8.

구면 피팅만으로는 볼록거울과 구면을 가진 다른 물체를 구별할 수 없다. 대상 스캔(시점 0)에서,
추정 구면의 확인된 반사 영역 안에 대해 두 통계량을 계산한다.

q (설계서 §6.8, 후보 판별식)
    영역 안에서 귀환이 하나라도 있는 빔 가운데 구면 너머의 귀환(rho > t1 + eps_r)이 있는 빔의
    비율이다. 불투명한 공은 q ~ 0, 거울은 큰 q를 준다. 투명 덮개도 (너머의 물체가 보이므로)
    큰 q를 주므로, q만으로는 거울과 유리를 가를 수 없다.

직접 관측 일치도(제안 판별식)
    영역 안의 먼 귀환마다 두 해석이 있다. 거울 가설은 물체를 복원점 P = M + (rho - t1) r에,
    투과 가설은 측정점 P' = S + rho d에 둔다. 센서가 직접 보는 나머지 모든 것(영역 밖 빔의
    귀환)이 기준 점군 D가 된다. 거울이면 P는 직접 보이는 면(센서 주변의 바닥, 벽, 물체) 위에
    놓이고 P'는 거울 뒤의 빈 공간에 놓인다. 유리이면 그 반대이다.
        ratio = median_i NN(P'_i, D) / median_i NN(P_i, D)
    ratio > 1이면 거울 가설이 직접 관측과 더 잘 맞는다. 판정 임계값은 1이다(조정하지 않음).
    같은 귀환에 대해 두 가설을 비교하는 값이기 때문이다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..correction import PointClass, SphereModel, recover_sphere
from ..preprocessing import Observations


@dataclass(frozen=True)
class DiscriminationParams:
    """광학적 판별 매개변수."""

    ratio_min: float = 1.0  # ratio가 이 값보다 크면 거울(정의에서 나온 값, 조정하지 않음)
    min_ghosts: int = 20  # 반사 오류점 후보가 이보다 적으면 판정 보류(undecided)

    def as_dict(self) -> dict:
        """결과 기록용 dict를 반환한다."""
        return asdict(self)


@dataclass
class Discrimination:
    """판별 결과. ``decided`` 가 False이면 거리 값과 ratio는 NaN이다."""

    decided: bool
    is_mirror: bool
    q: float  # 후보 판별식 q(보조 기록값)
    n_ghost: int  # 반사 오류점 후보로 분류된 귀환 수(두 귀환 합계)
    n_reference: int  # 기준 점군 D의 점 수
    nn_restored_median: float  # [m] 복원점 P에서 D까지 최근접 거리의 중앙값
    nn_straight_median: float  # [m] 측정점 P′에서 D까지 최근접 거리의 중앙값
    ratio: float
    frac_restored_closer: float  # P가 P′보다 D에 가까운 후보의 비율

    def as_dict(self) -> dict:
        """결과 기록용 dict를 반환한다."""
        return asdict(self)


def discriminate(obs: Observations, model: SphereModel, eps_r: float,
                 params: DiscriminationParams = DiscriminationParams()) -> Discrimination:
    """대상 스캔에서 반사 영역 안의 후보가 거울인지 판별한다(설계서 §6.8).

    인자:
        obs: 대상 시점(시점 0)의 관측. model: 반사 영역이 정해진 구면 모델.
        eps_r: 3분류의 거리 허용 오차 [m].
    """
    # 1) 두 귀환을 모두 3분류하고, 반사 오류점 후보의 복원점 P를 구한다
    cls, pts = [], []
    for k in range(2):  # k = 0: 가까운 귀환, 1: 먼 귀환
        r = recover_sphere(obs.S, obs.d, obs.rho[k], model, eps_r)
        cls.append(r.cls)
        pts.append(r.point)
    cls, pts = np.array(cls), np.array(pts)  # (2, N), (2, N, 3)
    valid = np.isfinite(obs.rho)
    in_region = (cls != PointClass.NOT_APPLICABLE).any(axis=0)  # (N,) 반사 영역에 닿고 귀환이 있는 빔
    ghost = (cls == PointClass.GHOST) & valid

    # 2) 후보 판별식 q(보조 기록값)
    anyret = valid[:, in_region].any(axis=0)
    beyond = ghost[:, in_region].any(axis=0)
    q = float(beyond[anyret].mean()) if anyret.any() else float("nan")

    # 3) 기준 점군 D: 반사 영역 밖 빔의 모든 귀환(센서가 직접 본 장면)
    X = obs.S[None] + obs.rho[..., None] * obs.d[None]  # (2, N, 3) 측정점 P′
    ref = X[:, ~in_region][valid[:, ~in_region]]
    n_g = int(ghost.sum())
    if n_g < params.min_ghosts or len(ref) == 0:
        return Discrimination(False, False, q, n_g, len(ref), float("nan"), float("nan"), float("nan"), float("nan"))

    # 4) 두 해석(P, P′)에서 D까지의 최근접 거리 중앙값을 비교
    tree = cKDTree(ref)
    d_rest = tree.query(pts[ghost])[0]  # 거울 가설: 복원점 P
    d_str = tree.query(X[ghost])[0]  # 투과 가설: 직선 위치 P′
    m_rest, m_str = float(np.median(d_rest)), float(np.median(d_str))
    ratio = m_str / max(m_rest, 1e-6)  # 1e-6 m 하한: 0으로 나누기 방지
    return Discrimination(True, ratio > params.ratio_min, q, n_g, len(ref), m_rest, m_str, ratio,
                          float(np.mean(d_rest < d_str)))


__all__ = ["DiscriminationParams", "Discrimination", "discriminate"]
