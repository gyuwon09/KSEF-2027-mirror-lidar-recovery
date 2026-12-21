"""구면 추정 피팅(설계서 §4.4, §6.7).

1. 선형(대수적) 해: Lee et al. (2016)의 치환 매개변수를 쓴다.
       p1 x + p2 y + p3 z + p4 = -(x^2 + y^2 + z^2),
       p1 = -2a, p2 = -2b, p3 = -2c, p4 = a^2 + b^2 + c^2 - R^2.
   풀기 전에 좌표를 중심으로 옮기고 크기를 맞춘다. 이는 수치 조건을 좋게 하기 위한 것일 뿐이며,
   대수적 피팅 결과는 평행이동과 균일한 크기 변환에 대해 변하지 않는다.
2. 기하학적 최소제곱: sum_i (||x_i - C|| - R)^2 (직교거리)를 선형 해에서 출발해
   Levenberg–Marquardt(LM)로 최소화한다.
3. 빔 거리 잔차 MLE(본 연구 제안): sum_i (rho_i - t1(C, R; S_i, d_i))^2 를 최소화한다.
   잡음이 빔 방향의 측정 거리에만 있다는 센서 모형과 일치한다(``fit_sphere_ray``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


def _normalise(X: np.ndarray):
    """X (N, 3)를 무게중심 mu와 RMS 거리 s로 정규화한다(설계서 §6.5). (Xn, mu, s)를 돌려준다."""
    mu = X.mean(axis=0)
    s = float(np.sqrt(np.mean(np.sum((X - mu) ** 2, axis=1))))  # 무게중심까지의 RMS 거리 [m]
    # 모든 점이 한 점에 겹치면(s = 0) 크기 변환을 하지 않는다.
    return (X - mu) / (s if s > 0 else 1.0), mu, (s if s > 0 else 1.0)


def fit_sphere_linear(points: np.ndarray, normalise: bool = True) -> tuple[np.ndarray, float, np.ndarray]:
    """선형 최소제곱 구면 피팅(설계서 §4.4).

    (C, R, p)를 돌려주며, p = (p1..p4)는 원래 좌표계의 치환 매개변수이다.
    점이 네 개 미만이거나 R^2 <= 0이면 ``ValueError``를 낸다.

    인자:
        points: (N, 3) 표면점 [m]
        normalise: True면 정규화 좌표에서 풀고 원래 단위로 되돌린다.
    """
    X = np.asarray(points, float)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) < 4:
        raise ValueError("need an (N>=4, 3) array of points")
    Xn, mu, s = _normalise(X) if normalise else (X, np.zeros(3), 1.0)
    # 1) 설계행렬 A = [x y z 1], 우변 Y = -(x^2 + y^2 + z^2)로 A ξ = Y를 lstsq로 푼다.
    A = np.c_[Xn, np.ones(len(Xn))]
    Y = -np.sum(Xn * Xn, axis=1)
    q, *_ = np.linalg.lstsq(A, Y, rcond=None)
    # 2) 정규화 좌표에서 중심과 반경을 복원한다. 근호 안이 양수가 아니면 후보를 폐기한다.
    Cn = -q[:3] / 2.0
    R2n = Cn @ Cn - q[3]
    if R2n <= 0.0:
        raise ValueError("non-positive R^2: candidate rejected")
    # 3) 원래 단위로 되돌린다: C = s C̃ + mu, R = s R̃ (설계서 §6.7-1).
    C = Cn * s + mu
    R = float(np.sqrt(R2n) * s)
    p = np.r_[-2.0 * C, C @ C - R * R]
    return C, R, p


def linear_condition_number(points: np.ndarray) -> float:
    """정규화한 선형 설계행렬 [x y z 1]의 조건수 κ = σ_max / σ_min (설계서 §6.5)."""
    Xn, _, _ = _normalise(np.asarray(points, float))
    return float(np.linalg.cond(np.c_[Xn, np.ones(len(Xn))]))


@dataclass
class SphereFit:
    """한 추정법의 구면 피팅 결과."""

    center: np.ndarray  # (3,) 구면 중심 C [m]
    radius: float  # 곡률반경 R [m]
    rms: float  # 잔차의 RMS [m](직교거리 피팅은 직교거리, 빔 거리 잔차 피팅은 거리 잔차)
    cov: np.ndarray | None  # (C, R)의 4x4 공분산: sigma0^2 (J^T J)^-1
    success: bool
    n_points: int

    @property
    def radius_std(self) -> float:
        """공분산에서 얻은 반경 R의 표준오차 [m]. 공분산이 없으면 NaN이다."""
        return float(np.sqrt(self.cov[3, 3])) if self.cov is not None else float("nan")


def fit_sphere_geometric(points: np.ndarray, init: tuple[np.ndarray, float] | None = None) -> SphereFit:
    """직교거리 구면 피팅(LM). 초기값을 주지 않으면 선형 해에서 출발한다.

    인자:
        points: (N, 3) 표면점 [m]
        init: 초기값 (C, R). None이면 ``fit_sphere_linear``의 결과를 쓴다.
    """
    X = np.asarray(points, float)
    if init is None:
        C0, R0, _ = fit_sphere_linear(X)
    else:
        C0, R0 = np.asarray(init[0], float), float(init[1])

    # 매개변수 p = (Cx, Cy, Cz, R), 잔차 e_i = ||x_i - C|| - R
    def resid(p):
        return np.linalg.norm(X - p[:3], axis=1) - p[3]

    # 해석적 야코비안: ∂e_i/∂C = -(x_i - C)/||x_i - C||, ∂e_i/∂R = -1
    def jac(p):
        u = X - p[:3]
        dist = np.linalg.norm(u, axis=1, keepdims=True)
        return np.c_[-u / dist, -np.ones(len(X))]

    sol = least_squares(resid, np.r_[C0, R0], jac=jac, method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    # LM은 R의 부호를 제한하지 않으므로 반경은 |R|로 보고한다.
    C, R = sol.x[:3], float(abs(sol.x[3]))
    r = sol.fun
    # 매개변수 공분산 sigma0^2 (J^T J)^-1, sigma0^2 = SSR / (N - 4) (Lee et al. (2016)의 매개변수 MSE와 같은 방법)
    dof = max(len(X) - 4, 1)
    s0 = float(r @ r / dof)
    try:
        cov = s0 * np.linalg.inv(sol.jac.T @ sol.jac)
    except np.linalg.LinAlgError:
        cov = None
    return SphereFit(C, R, float(np.sqrt(np.mean(r * r))), cov, bool(sol.success), len(X))


def ray_sphere_t1_smooth(S: np.ndarray, d: np.ndarray, C: np.ndarray, R: float):
    """앞쪽 교점 거리 t1과, 스치듯 지날 때도 연속인 비껴감 항 miss를 구한다(설계서 §4.5, §6.7).

    t1 = (-B - sqrt(max(D, 0)))/2, miss = sqrt(max(-D, 0))/2, D = B^2 - 4K.
    빔이 구면과 만나면(D >= 0) miss = 0이고, 비껴가면 t1은 최근접점까지의 거리 -B/2가 되며
    miss > 0이 빔이 구면에서 벗어난 정도를 나타낸다.

    인자:
        S, d: (N, 3) 빔 원점 [m]과 단위 방향
        C, R: 구면 중심 [m]과 반경 [m]
    반환:
        (t1, miss), 각각 (N,) [m]
    """
    # 광선 X(t) = S + t d를 구면 식에 대입한 2차방정식 t^2 + B t + K = 0의 계수(§4.5)
    oc = S - C
    B = 2.0 * np.sum(d * oc, axis=-1)
    K = np.sum(oc * oc, axis=-1) - R * R
    D = B * B - 4.0 * K  # 판별식; D < 0이면 교차하지 않음
    return (-B - np.sqrt(np.maximum(D, 0.0))) / 2.0, np.sqrt(np.maximum(-D, 0.0)) / 2.0


def fit_sphere_ray(S: np.ndarray, d: np.ndarray, rho: np.ndarray,
                   init: tuple[np.ndarray, float]) -> SphereFit:
    """빔 거리 잔차 구면 피팅(본 연구 제안, 설계서 §6.7):
    ``init``에서 출발해 sum_i (rho_i - t1(C, R; S_i, d_i) + miss_i)^2 를 최소화한다.

    S, d : (N, 3) 빔 원점 [m]과 단위 방향, rho : (N,) 빔 원점에서 잰 편도 측정 거리 [m].
    이 모형에서 잡음원은 측정 거리 잡음뿐이다(각도 정확도 ±0.01°는 무시). 잡음 모형이
    실제와 일치하므로 점 수가 늘면 참값으로 수렴하며(MLE), 직교거리 피팅이 빔 방향 잡음에서
    보이는 반경 편향이 없다.
    """
    S = np.asarray(S, float)
    d = np.asarray(d, float)
    rho = np.asarray(rho, float)

    # 빔이 구면을 비껴가면 miss를 더해 잔차가 연속이 되게 한다(비껴간 만큼 잔차가 커진다).
    def resid(p):
        t1, miss = ray_sphere_t1_smooth(S, d, p[:3], p[3])
        return rho - t1 + miss

    # 야코비안은 LM의 유한 차분으로 구한다.
    sol = least_squares(resid, np.r_[np.asarray(init[0], float), float(init[1])], method="lm",
                        xtol=1e-12, ftol=1e-12, gtol=1e-12)
    r = sol.fun
    # 공분산 sigma0^2 (J^T J)^-1: 정보 충분성의 예상 복원 오차 e_pred 계산에 쓴다(sufficiency.py).
    dof = max(len(rho) - 4, 1)
    s0 = float(r @ r / dof)
    try:
        cov = s0 * np.linalg.inv(sol.jac.T @ sol.jac)
    except np.linalg.LinAlgError:
        cov = None
    # t1은 R^2에만 의존하므로 R의 부호는 의미가 없어 |R|을 쓴다.
    return SphereFit(sol.x[:3].copy(), float(abs(sol.x[3])), float(np.sqrt(np.mean(r * r))), cov,
                     bool(sol.success), len(rho))
