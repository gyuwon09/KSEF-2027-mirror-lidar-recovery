"""구면 추정의 정보 충분성 평가(설계서 §6.5).

구면 추정의 표면점 집합으로부터 네 가지 지표를 계산한다. 어느 지표도 정답 정보를
쓰지 않는다.

  n_distinct  표면점 집합에 들어 있는 서로 다른 빔 (시점, 픽셀)의 수. 정지한 센서의
              반복 프레임은 같은 빔을 다시 잴 뿐이므로 따로 센다.
  kappa       정규화한 선형 설계행렬 [x y z 1]의 조건수(§6.5-2).
  z_curv      곡률 검출 가능성: 같은 빔 거리 잔차로 맞춘 구면과 평면의 우도비 통계량,
              z = sqrt((SSR_plane - SSR_sphere) / s^2),  s^2 = SSR_sphere / (N - 4).
              표준 근사로는 "표면이 평면"이라는 가설 아래에서 z^2 ~ chi^2(1)이지만, 평면은 구면
              모형의 경계(R → ∞)라서 이 근사가 엄밀히 성립하지 않는다(설계서 §6.13).
  e_pred      예상 복원 오차: Dual Return 빔들에 대한 2 L_i sigma_delta,i 의 중앙값
              (설계서 §4.8). sigma_delta,i 는 그 빔의 반사 지점 M에서 법선 각도의 표준편차로,
              (C, R)의 공분산을 전파해 구하며, L_i = rho_far,i - t1,i 이다.

임계값 객체가 지표를 판정으로 바꾼다. 임계값은 기준 설정용 데이터(실험 E3)에서만
정하며, 평가용 데이터에서는 정하지 않는다(설계서 §8.5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import least_squares

from ..preprocessing import Observations, split_returns
from .sphere_fit import SphereFit, linear_condition_number, ray_sphere_t1_smooth


@dataclass(frozen=True)
class SufficiencyThresholds:
    """설정된 기준을 모두 만족하면 채택한다. ``None`` = 그 기준을 쓰지 않는다.

    E3 채택 규칙(설계서 §6.5)은 서로 다른 빔 >= 20 그리고 e_pred <= 4.67 cm이다.
    """

    n_min: int | None = 20
    kappa_max: float | None = None
    z_min: float | None = None
    e_pred_max: float | None = None  # [m]

    def as_dict(self) -> dict:
        """임계값을 dict로 돌려준다(실험 기록용)."""
        return asdict(self)

    def failed_checks(self, rep: "SufficiencyReport") -> list[str]:
        """``rep``이 만족하지 못한 기준의 이름 목록(비어 있으면 채택)."""
        # 지표가 NaN/inf(계산 불가)이면 해당 기준은 불통과로 본다.
        checks = {
            "n_distinct": self.n_min is None or rep.n_distinct >= self.n_min,
            "kappa": self.kappa_max is None or (np.isfinite(rep.kappa) and rep.kappa <= self.kappa_max),
            "z_curv": self.z_min is None or (np.isfinite(rep.z_curv) and rep.z_curv >= self.z_min),
            "e_pred": self.e_pred_max is None or (np.isfinite(rep.e_pred) and rep.e_pred <= self.e_pred_max),
        }
        return [name for name, ok in checks.items() if not ok]

    def accepts(self, rep: "SufficiencyReport") -> bool:
        """모든 설정 기준을 만족하면 True이다."""
        return not self.failed_checks(rep)


@dataclass
class SufficiencyReport:
    """정보 충분성 지표와 판정 결과."""

    n_points: int = 0  # 표면점 수(반복 프레임 포함)
    n_distinct: int = 0  # 서로 다른 빔 (시점, 픽셀) 수
    kappa: float = float("nan")  # 조건수 κ
    z_curv: float = float("nan")  # 곡률 통계량 z
    sigma_range: float = float("nan")  # 빔 거리 잔차 피팅의 잔차 표준편차 [m]
    sigma_R: float = float("nan")  # 공분산에서 얻은 반경 표준오차 [m]
    e_pred: float = float("nan")  # 예상 복원 오차 [m]
    n_dual_on_sphere: int = 0  # 가까운 귀환이 추정 구면 위에 있는 Dual Return 빔 수
    sufficient: bool = False
    failed: list = field(default_factory=list)  # 만족하지 못한 기준 이름

    def as_dict(self) -> dict:
        """지표를 dict로 돌려준다(실험 기록용)."""
        return asdict(self)


# ----- 같은 빔 거리 잔차로 맞춘 평면 ------------------------------------------------------------
def _plane_from_angles(p):
    """매개변수 (θ, φ, c)를 단위 법선 n(구면좌표)과 오프셋 c로 바꾼다(평면 n·x = c)."""
    th, ph, c = p
    n = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    return n, c


def fit_plane_ray(S: np.ndarray, d: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, float, float]:
    """sum (rho - t)^2 를 최소화하는 평면 n·x = c를 구한다. t는 광선과 평면의 교점 거리이다.
    (n, c, SSR)을 돌려준다.

    구면의 빔 거리 잔차 피팅과 같은 잔차 정의를 써서, 곡률 통계량 z의 귀무 모형(평면)으로 쓴다.
    법선을 두 각도로 매개변수화해 |n| = 1 제약 없이 3개 매개변수로 푼다.
    """
    X = S + rho[:, None] * d
    # 초기값: 점들의 주성분 분석(SVD)에서 분산이 가장 작은 방향을 법선으로 삼는다.
    q = X.mean(axis=0)
    n0 = np.linalg.svd(X - q, full_matrices=False)[2][-1]
    th0, ph0 = np.arccos(np.clip(n0[2], -1, 1)), np.arctan2(n0[1], n0[0])

    def resid(p):
        n, c = _plane_from_angles(p)
        # 광선 S + t d와 평면 n·x = c의 교점 거리 t = (c - S·n) / (d·n)
        den = d @ n
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)  # 광선이 평면과 평행할 때 0으로 나누기 방지
        return rho - (c - S @ n) / den

    sol = least_squares(resid, [th0, ph0, n0 @ q], method="lm", xtol=1e-12, ftol=1e-12)
    n, c = _plane_from_angles(sol.x)
    return n, c, float(sol.fun @ sol.fun)


def curvature_z(S, d, rho, fit: SphereFit) -> tuple[float, float]:
    """(z_curv, s): 구면 대 평면 우도비 통계량과 잔차 표준편차 s [m]를 돌려준다.

    구면(매개변수 4개)과 평면(3개)의 잔차 제곱합 차이를 구면 잔차 분산 s^2로 나눈 뒤 제곱근을 취한다.
    """
    # 구면의 빔 거리 잔차 제곱합 SSR_sphere와 잔차 분산 s^2 = SSR_sphere / (N - 4)
    t1, miss = ray_sphere_t1_smooth(S, d, fit.center, fit.radius)
    r = rho - t1 + miss
    ssr_s = float(r @ r)
    dof = max(len(rho) - 4, 1)
    s2 = ssr_s / dof
    ssr_p = fit_plane_ray(S, d, rho)[2]
    # 평면이 구면보다 더 잘 맞는 경우(수치 오차)는 0으로 자른다. 잔차가 0이면 z = inf이다.
    return float(np.sqrt(max(ssr_p - ssr_s, 0.0) / s2)) if s2 > 0 else float("inf"), float(np.sqrt(s2))


# ----- 공분산을 표면 법선으로 전파 --------------------------------------------------------------
def _normals(S, d, p):
    """매개변수 p = (C, R)일 때 각 빔의 반사 지점 M에서의 바깥 법선 n = (M - C)/R과 miss를 돌려준다."""
    t1, miss = ray_sphere_t1_smooth(S, d, p[:3], p[3])
    M = S + t1[:, None] * d
    return (M - p[:3]) / p[3], miss


def normal_angle_std(S: np.ndarray, d: np.ndarray, fit: SphereFit, h: float = 1e-6) -> np.ndarray:
    """빔별 반사 지점 M에서의 법선 각도 표준편차 sigma_delta [rad]를 구한다(중심 차분).

    법선 n의 (C, R)에 대한 야코비안 J_i (3x4)를 수치 미분으로 구하고, 1차 오차 전파
    Var(δn_i) ≈ tr(J_i Σ J_i^T)로 계산한다. Σ는 ``fit.cov``이다.

    인자:
        S, d: (N, 3) 빔 원점 [m]과 단위 방향
        h: 중심 차분의 매개변수 간격 [m]
    반환:
        (N,) sigma_delta [rad]
    """
    p0 = np.r_[fit.center, fit.radius]
    J = np.empty((len(S), 3, 4))  # (N, 3, 4) 빔별 ∂n/∂(Cx, Cy, Cz, R)
    for k in range(4):
        e = np.zeros(4)
        e[k] = h
        J[:, :, k] = (_normals(S, d, p0 + e)[0] - _normals(S, d, p0 - e)[0]) / (2 * h)
    var = np.einsum("nik,kl,nil->n", J, fit.cov, J)  # 단위 법선에서는 |dn|^2 ≈ (각도)^2
    return np.sqrt(np.maximum(var, 0.0))


def assess(obs: Observations, est, eps_s: float, tau: float,
           thresholds: SufficiencyThresholds | None = None) -> SufficiencyReport:
    """``est``의 제안 추정(빔 거리 잔차)에 대해 §6.5의 지표를 계산하고 채택 여부를 판정한다.

    인자:
        est: ``SphereEstimate``. "ray" 피팅과 그 공분산이 없으면 "no estimate"로 불통과 처리한다.
        eps_s: 가까운 귀환이 추정 구면 위에 있다고 볼 허용 거리 [m]
        tau: Dual Return으로 볼 최소 거리 차 [m]
        thresholds: 판정 기준. None이면 기본값(서로 다른 빔 >= 20만 검사)을 쓴다.
    """
    rep = SufficiencyReport()
    fit = est.fits.get("ray") if est is not None and est.ok else None
    if fit is None or est.surface_beams is None or fit.cov is None or not np.all(np.isfinite(fit.cov)):
        rep.failed = ["no estimate"]
        return rep
    # 1) 표면점 집합 기반 지표: 점 수, 서로 다른 빔 수, 조건수, 곡률 통계량, 반경 표준오차
    b = est.surface_beams
    S, d, rho = obs.S[b], obs.d[b], est.surface_rho
    rep.n_points = int(b.size)
    rep.n_distinct = int(np.unique(np.c_[obs.view_ids[b], obs.pixel[b]], axis=0).shape[0])
    rep.kappa = linear_condition_number(S + rho[:, None] * d)
    rep.z_curv, rep.sigma_range = curvature_z(S, d, rho, fit)
    rep.sigma_R = float(np.sqrt(max(fit.cov[3, 3], 0.0)))

    # 2) 가까운 귀환이 추정 구면 위에 있는 Dual Return 빔 = 거울에서 반사되는 빔
    sp = split_returns(obs, tau)
    dual = np.flatnonzero(sp.dual)
    if dual.size:
        t1, miss = ray_sphere_t1_smooth(obs.S[dual], obs.d[dual], fit.center, fit.radius)
        on = (miss == 0) & (np.abs(sp.rho_near[dual] - t1) <= eps_s)
        dual, t1 = dual[on], t1[on]
    rep.n_dual_on_sphere = int(dual.size)
    # 3) 예상 복원 오차 e_pred = median_i(2 L_i sigma_delta,i), L_i = 거울–물체 거리(§4.8 E ≈ 2Lδ)
    if dual.size:
        L = sp.rho_far[dual] - t1
        sd = normal_angle_std(obs.S[dual], obs.d[dual], fit)
        rep.e_pred = float(np.median(2.0 * L * sd))

    # 4) 임계값으로 판정
    rep.failed = (thresholds or SufficiencyThresholds()).failed_checks(rep)
    rep.sufficient = not rep.failed
    return rep


__all__ = ["SufficiencyThresholds", "SufficiencyReport", "assess", "curvature_z", "fit_plane_ray",
           "normal_angle_std"]
