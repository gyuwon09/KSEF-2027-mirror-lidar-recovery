"""구면 RANSAC(Sphere RANSAC, 설계서 §6.4).

한 평면에 놓이지 않은 네 점으로 이루어진 최소 표본에서 §4.4의 선형 방정식으로 구면을
구한다. |‖G_i - C‖ - R| <= ε_s 인 점이 inlier이다. inlier가 가장 많은 모델을 고르며,
동점이면 절대 잔차의 합이 작은 쪽을 고른다. 여기서 RANSAC은 이상점 제거만 맡고,
정밀한 추정은 inlier에 대해 §6.7의 피팅으로 한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RansacResult:
    """RANSAC으로 고른 최적 구면과 그 inlier 정보."""

    center: np.ndarray  # (3,) 구면 중심 C [m]
    radius: float  # 곡률반경 R [m]
    inliers: np.ndarray  # (N,) bool 마스크, True = inlier
    score: float  # 구면 일치율 S_sphere = N_inlier / N_cluster
    iterations: int  # 시도한 표본 추출 횟수(퇴화 표본 포함)


def _sphere_from_4(P: np.ndarray):
    """네 점 P (4, 3)을 지나는 구면 (C, R)을 구한다. 퇴화(공면)하거나 R^2 <= 0이면 None이다.

    §4.4의 선형식 p1 x + p2 y + p3 z + p4 = -(x^2 + y^2 + z^2)를 4x4 연립방정식으로 정확히 푼다.
    """
    A = np.c_[P, np.ones(4)]
    # 행렬식이 0에 가까우면 네 점이 한 평면(또는 원) 위에 있어 구면이 정해지지 않는다.
    if abs(np.linalg.det(A)) < 1e-12:
        return None
    p = np.linalg.solve(A, -np.sum(P * P, axis=1))
    C = -p[:3] / 2.0  # a = -p1/2, b = -p2/2, c = -p3/2
    R2 = C @ C - p[3]  # R^2 = a^2 + b^2 + c^2 - p4
    return (C, float(np.sqrt(R2))) if R2 > 0 else None


def ransac_sphere(X: np.ndarray, eps_s: float, rng: np.random.Generator, n_iter: int = 500,
                  r_max: float = 50.0) -> RansacResult | None:
    """한 군집의 점 X에 구면 RANSAC을 적용한다.

    인자:
        X: (N, 3) 거울 표면 후보점 G [m]
        eps_s: inlier 허용 잔차 ε_s [m]
        n_iter: 무작위 표본 추출 횟수
        r_max: 받아들이는 최대 반경 [m]. 거의 평면인 점에서 생기는 거대한 구면을 버린다.
    반환:
        최적 구면의 ``RansacResult``. 점이 4개 미만이거나 유효한 구면이 하나도 없으면 None이다.
    """
    X = np.asarray(X, float)
    n = len(X)
    if n < 4:
        return None
    best = None
    for it in range(n_iter):
        # 1) 서로 다른 네 점을 뽑아 임시 구면을 만든다.
        idx = rng.choice(n, 4, replace=False)
        sph = _sphere_from_4(X[idx])
        if sph is None or sph[1] > r_max:
            continue
        # 2) 모든 점의 직교거리 잔차 |‖G_i - C‖ - R|로 inlier를 센다.
        res = np.abs(np.linalg.norm(X - sph[0], axis=1) - sph[1])
        inl = res <= eps_s
        # 3) 비교 기준: inlier 수가 많을수록, 동점이면 inlier 잔차 합이 작을수록 좋다.
        key = (int(inl.sum()), -float(res[inl].sum()))
        if best is None or key > best[0]:
            best = (key, sph, inl)
    if best is None:
        return None
    (_, _), (C, R), inl = best
    return RansacResult(C, R, inl, float(inl.mean()), n_iter)
