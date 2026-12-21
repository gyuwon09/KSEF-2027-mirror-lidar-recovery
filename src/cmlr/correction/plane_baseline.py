"""평면 거울 가정의 보정, 평면 근사 비교 방법 B2(설계서 §8.4).

경험적 z 보정을 뺀 Shadow Boxing 식 (2)이다. 표면점에 전체 최소제곱(TLS) 평면 하나를 맞추고,
모든 빔에 같은 전역 하우스홀더 반사 하나를 적용한다. 구면의 빔별 접평면을 쓰는 제안 방법
(``householder.py``)과 비교하기 위한 기준선이다.
"""

from __future__ import annotations

import numpy as np

from ..geometry import normalize, reflect
from ..preprocessing import Observations
from .householder import Recovery, RecoveryResult
from .mirror_model import PointClass, classify_by_range


def fit_plane(X: np.ndarray, toward: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """전체 최소제곱(TLS) 평면 (점 q, 단위 법선 n)을 구한다. n은 ``toward`` 쪽을 향하게 한다.

    X는 (N, 3) 표면점 [m], toward는 보통 센서 위치이다.
    """
    q = X.mean(axis=0)
    # 중심을 뺀 점들의 가장 작은 특이값에 대응하는 방향 = 평면 법선
    n = np.linalg.svd(X - q, full_matrices=False)[2][-1]
    if (toward - q) @ n < 0:
        n = -n
    return q, n


def recover_plane(S: np.ndarray, d: np.ndarray, rho: np.ndarray, q: np.ndarray, n: np.ndarray,
                  eps_r: float = 0.05, region_mask: np.ndarray | None = None) -> RecoveryResult:
    """평면 (q, n)으로 분류하고 복원한다. n은 센서 쪽을 향한다.

    ``region_mask`` 로 제한하지 않으면, 앞쪽에서 무한 평면과 만나는 모든 빔을 거울에
    도달한 것으로 본다. 보류는 하지 않는다.
    """
    S = np.asarray(S, float)
    d = np.asarray(d, float)
    rho = np.asarray(rho, float)
    n = normalize(np.asarray(n, float))
    # 1) 광선과 평면의 교점 거리 t1 = (q − S)·n / (d·n)
    denom = d @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = ((np.asarray(q) - S) @ n) / denom
    # 평면의 앞면을 향하고(d·n < 0) 교점이 원점 앞(t1 > 0)인 빔만 사용
    t1 = np.where((denom < 0.0) & (t1 > 0.0), t1, np.nan)
    if region_mask is not None:
        t1 = np.where(np.asarray(region_mask, bool), t1, np.nan)
    M = S + t1[..., None] * d
    # 2) 구면 모델과 같은 3분류
    cls = classify_by_range(rho, t1, eps_r)
    # 3) 모든 빔에 공통인 하우스홀더 행렬 H = I − 2nnᵀ 로 P = M + H(P′ − M)
    H = np.eye(3) - 2.0 * np.outer(n, n)
    P_measured = S + rho[..., None] * d
    P = P_measured.copy()
    ghost = cls == PointClass.GHOST
    P[ghost] = ((P_measured - M) @ H.T + M)[ghost]
    nn = np.broadcast_to(n, M.shape)  # 모든 빔에서 같은 법선
    return RecoveryResult(point=P, cls=cls, held=np.zeros(np.shape(rho), bool), t1=t1,
                          mirror_point=M, normal=nn, reflected_dir=reflect(d, nn))


def recover_observations_plane(obs: Observations, q: np.ndarray, n: np.ndarray, region_mask: np.ndarray,
                               eps_r: float) -> Recovery:
    """:func:`recover_plane` 을 모든 빔의 두 귀환에 각각 적용한다(보류하는 점은 없다)."""
    cls, pts = [], []
    for k in range(2):  # k = 0: 가까운 귀환, 1: 먼 귀환
        r = recover_plane(obs.S, obs.d, obs.rho[k], q, n, eps_r, region_mask)
        cls.append(r.cls)
        pts.append(r.point)
    return Recovery(np.array(cls), np.array(pts), np.zeros((2, len(obs.S)), bool))


__all__ = ["fit_plane", "recover_plane", "recover_observations_plane"]
