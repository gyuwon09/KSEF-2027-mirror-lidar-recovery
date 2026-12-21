"""반사 영역(테두리) 추정, 설계서 §6.9.

추정한 구면 방정식은 구 전체를 나타내므로, 실제로 반사하는 부분은 따로 찾아야 한다. 그렇지
않으면 거울 옆을 지나 그 뒤의 배경에 맞은 빔(측정 거리 > t1)까지 잘못 "복원"하게 된다.

사용하는 근거는 테두리 틀이다. 거울 캡은 원형 테두리에서 끝나고, 그 둘레의 틀은 테두리 평면에
놓인 불투명한 난반사 고리이다. 따라서 틀에서 온 귀환은 연장한 구면 위(또는 그 바깥 몇 cm
이내)에 있으면서 거울 캡의 바깥에 놓인다. 설계서는 가장 바깥쪽 *거울 표면* 귀환을 테두리로
삼는 것을 금지한다(그 점들은 캡 가운데 직접 귀환을 보내는 부분만 덮는다). 틀은 거울 표면 귀환
모델과 독립적으로 검출한다.

    1. 껍질 점      : 추정 구면에서 [-eps_in, +eps_out] 안에 있는 모든 귀환 중,
                       표면점 집합 주변의 관심 영역 안에 있는 것
    2. 틀 후보      : 껍질 점 중 표면점 집합의 각도 볼록 껍질 바깥에 있는 것
                       (표면점 집합 자체는 캡이다, 설계서 §6.2)
    3. RANSAC 3차원 원: 이 구면의 테두리라는 제약을 둔다
                       (원 중심이 구의 축 위, 원이 구면 위 또는 바로 바깥, 표면점 집합이
                       테두리 안쪽: 거울 표면 귀환은 캡에서 온다. 마지막 조건이 없으면 다른
                       면(예: 바닥)이 연장 구면을 자르는 원이 테두리로 통과할 수 있다. 틀 귀환이
                       드문 1 cm 틀의 E4 실행에서 발견했다)
    4. 정제         : 전체 최소제곱(TLS) 평면을 맞춘 뒤, 그 평면 안에서 대수적 원을 맞춘다
    5. 반사 영역    : v = (B - C)/|B - C|, alpha = arcsin((w - margin)/R)  (설계서 §6.9)

어느 검사라도 실패하면 영역은 "확인되지 않음"이 되고, 호출한 쪽에서 해당 빔을 모두 보류한다(§6.13).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from ..preprocessing import Observations


@dataclass(frozen=True)
class RegionParams:
    """테두리 추정 매개변수. 길이 단위는 [m]이다.

    eps_in / eps_out: 구면 주위 껍질의 안쪽·바깥쪽 폭. 틀은 구면 바깥으로 최대
        sqrt((R cos a)^2 + (w + f)^2) - R 만큼 떨어져 있다(R = 0.5 m, w = 0.425 m,
        틀 폭 f = 3 cm이면 2.6 cm). 여기에 거리 잡음(3 sigma = 3 cm)을 더한다.
    w_max: 고려하는 거울 반폭의 최댓값(관심 영역).
    inlier: 귀환을 틀로 셀 때 원까지 거리의 상한.
    margin: 반사 영역을 이만큼 줄인다(테두리 반경 w - margin). 평가용 데이터가 아니라
        기준 설정용 데이터(실험 E4-A)에서 정했다.
    """

    eps_in: float = 0.03
    eps_out: float = 0.06
    w_max: float = 0.75
    inlier: float = 0.03
    min_inliers: int = 8  # 테두리로 인정할 최소 inlier 수
    max_gap_deg: float = 180.0  # 둘레 관측의 최대 각도 공백 [°] (둘레의 절반 이상 관측)
    max_axis_tilt_deg: float = 10.0  # 원의 법선과 구 축(B − C) 사이 허용 기울기 [°]
    surface_inside: float = 0.95  # 테두리 안쪽에 있어야 하는 표면점 비율
    surface_tol_deg: float = 0.5  # 표면점이 테두리 안쪽인지 볼 때의 각도 여유 [°]
    circle_excess: tuple[float, float] = (-0.03, 0.06)  # 원 위의 점의 |X − C| − R 허용 범위 [m]
    ransac_iter: int = 400
    margin: float = 0.01  # 테두리 여백. E4-A의 기준 설정용 데이터에서 정함

    def as_dict(self) -> dict:
        """결과 기록용 dict를 반환한다."""
        return asdict(self)


@dataclass
class RegionEstimate:
    """반사 영역 추정 결과. ``ok`` 가 False이면 ``reason`` 에 실패 이유가 담긴다."""

    ok: bool
    reason: str = ""
    center: np.ndarray | None = None  # 테두리 원의 중심 B
    radius: float = float("nan")  # 테두리 원의 반경(여백 적용 전) [m]
    axis: np.ndarray | None = None  # v = (B - C)/|B - C|
    alpha: float | None = None  # 확인된 반사 영역의 반각(여백 적용 후) [rad]
    n_candidates: int = 0  # 틀 후보 점 수
    n_inliers: int = 0  # 최종 원의 inlier 수
    max_gap_deg: float = float("nan")  # inlier 둘레의 가장 큰 각도 공백 [°]
    axis_tilt_deg: float = float("nan")  # 원의 법선과 구 축 사이 각도 [°]
    frame_points: np.ndarray | None = None  # inlier 점(그림용)

    def summary(self) -> dict:
        """보고용 요약 dict(배열 제외, 각도는 도 단위)를 반환한다."""
        return {"ok": self.ok, "reason": self.reason, "rim_radius": self.radius,
                "alpha_deg": None if self.alpha is None else float(np.degrees(self.alpha)),
                "n_candidates": self.n_candidates, "n_inliers": self.n_inliers,
                "max_gap_deg": self.max_gap_deg, "axis_tilt_deg": self.axis_tilt_deg}


def _basis(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """단위벡터 a에 수직인 정규직교 기저 (e1, e2)를 만든다."""
    # a와 거의 평행하지 않은 좌표축을 골라 외적이 0이 되지 않게 한다
    e1 = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


def _gnomonic(V: np.ndarray, C: np.ndarray, a: np.ndarray):
    """점 V의 C 기준 방향을 축 a에 수직인 평면에 중심 투영(gnomonic)한다.

    반환: (N, 2) 투영 좌표와 (N,) cos(축과의 각도). cos ≤ 0인 점(축 반대쪽 반구)은 투영이
    의미가 없으므로 호출한 쪽에서 걸러야 한다. 중심 투영은 C를 지나는 평면을 직선으로 옮기므로,
    방향들의 "각도 볼록 껍질"을 2차원 볼록 껍질로 구할 수 있다.
    """
    e1, e2 = _basis(a)
    w = (V - C) / np.linalg.norm(V - C, axis=1, keepdims=True)
    c = w @ a
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.c_[(w @ e1) / c, (w @ e2) / c], c


def _circle3(p: np.ndarray):
    """세 점을 지나는 원: 중심, 단위 법선, 반경을 반환한다(세 점이 한 직선 위면 None)."""
    a, b, c = p
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = n @ n
    if nn < 1e-12:  # 세 점이 거의 일직선(외적의 크기 ≈ 0)
        return None
    # 삼각형 외심 공식
    centre = a + (np.cross(n, ab) * (ac @ ac) + np.cross(ac, n) * (ab @ ab)) / (2.0 * nn)
    return centre, n / np.sqrt(nn), float(np.linalg.norm(a - centre))


def _circle_dist(X: np.ndarray, B: np.ndarray, n: np.ndarray, r: float) -> np.ndarray:
    """(N, 3) 점들에서 3차원 원(중심 B, 법선 n, 반경 r)까지의 최단 거리 [m]."""
    D = X - B
    h = D @ n  # 원 평면에서의 높이
    rad = np.linalg.norm(D - h[:, None] * n, axis=1)  # 원 평면 안에서 B까지의 거리
    return np.sqrt(h**2 + (rad - r) ** 2)


def _rim_ok(B, n, r, C, R, p: RegionParams, Gu: np.ndarray) -> tuple[bool, float]:
    """원 (B, n, r)이 구 (C, R)의 테두리일 수 있는지 검사한다.

    Gu: 표면점 집합의 점들의 C 기준 단위 방향벡터.
    반환: (통과 여부, 원의 법선과 구 축 사이 기울기 [°]).
    """
    u = B - C  # 구 중심에서 원 중심으로 가는 벡터(구의 축 방향)
    lu = np.linalg.norm(u)
    # 반경이 3 cm 미만이거나 w_max보다 큰 원은 거울 테두리로 보지 않는다
    if lu < 1e-9 or not 0.03 <= r <= p.w_max:
        return False, 90.0
    # 1) 원 중심이 구의 축 위: 원의 법선 n과 축 u가 거의 평행
    tilt = float(np.degrees(np.arccos(min(1.0, abs(u @ n) / lu))))
    # 2) 원이 구면 위 또는 바로 바깥: 원 위의 점과 C의 거리 sqrt(|u|^2 + r^2)에서 R을 뺀 값
    excess = np.sqrt(lu**2 + r**2) - R
    if not (tilt <= p.max_axis_tilt_deg and p.circle_excess[0] <= excess <= p.circle_excess[1]):
        return False, tilt
    # 3) 표면점 집합이 테두리 안쪽: 축과의 각도가 테두리의 각반경 arcsin(r/R)(+여유) 이내
    cos_lim = np.cos(np.arcsin(min(1.0, r / R)) + np.radians(p.surface_tol_deg))
    inside = np.mean(Gu @ (u / lu) >= cos_lim)
    return bool(inside >= p.surface_inside), tilt


def _max_gap_deg(X: np.ndarray, B: np.ndarray, n: np.ndarray) -> float:
    """원 (B, n) 둘레에서 점 X들의 방위각 사이 가장 큰 공백 [°]. 360°에 가까울수록 일부만 관측된 것이다."""
    e1, e2 = _basis(n)
    ang = np.sort(np.arctan2((X - B) @ e2, (X - B) @ e1))
    if ang.size < 2:
        return 360.0
    gaps = np.diff(np.r_[ang, ang[0] + 2.0 * np.pi])  # 마지막 점에서 첫 점으로 돌아오는 공백 포함
    return float(np.degrees(gaps.max()))


def estimate_region(obs: Observations, C: np.ndarray, R: float, surface_beams: np.ndarray,
                    params: RegionParams = RegionParams(), rng: np.random.Generator | None = None) -> RegionEstimate:
    """구 (C, R)의 거울 캡(축 v, 반각 alpha)을 추정한다.

    인자:
        obs: 구면 추정에 쓴 관측(모든 시점, 모든 귀환을 사용).
        surface_beams: 표면점 집합에 속한 빔의 인덱스(구면 추정 결과).
        rng: RANSAC 난수 생성기(None이면 시드 0).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    C = np.asarray(C, float)
    out = RegionEstimate(ok=False)
    # 표면점 G: 표면점 집합에 속한 빔의 가장 가까운 귀환 위치
    G = obs.points(np.nanmin(np.where(np.isfinite(obs.rho), obs.rho, np.inf), axis=0))[surface_beams]
    if len(G) < 3:
        out.reason = "surface set too small"
        return out
    Gu = (G - C) / np.linalg.norm(G - C, axis=1, keepdims=True)  # (N_G, 3) C 기준 단위 방향
    a = Gu.mean(axis=0)  # 표면점 평균 방향(관심 영역과 투영의 축)
    a /= np.linalg.norm(a)

    # 1. 껍질 점(모든 빔의 두 귀환)
    X = (obs.S[None] + obs.rho[..., None] * obs.d[None]).reshape(-1, 3)
    X = X[np.isfinite(X).all(axis=1)]
    ds = np.linalg.norm(X - C, axis=1) - R  # 구면까지의 부호 있는 거리 [m] (바깥 +)
    roi = np.degrees(np.arccos(np.clip(((X - C) / np.linalg.norm(X - C, axis=1, keepdims=True)) @ a, -1, 1)))
    # 관심 영역: 평균 방향에서 2 arcsin(w_max/R) 이내(최대 90°), 설계서 §6.9
    theta_roi = min(90.0, 2.0 * np.degrees(np.arcsin(min(1.0, params.w_max / R))))
    shell = (ds >= -params.eps_in) & (ds <= params.eps_out) & (roi <= theta_roi)
    X = X[shell]
    # 2. 표면점 집합의 각도 볼록 껍질 바깥(표면점 집합은 캡이다)
    pg, _ = _gnomonic(G, C, a)
    px, cx = _gnomonic(X, C, a)
    try:
        hull = ConvexHull(pg)
        # hull.equations의 각 행 (법선, 오프셋)에 대해 모든 값이 0 이하이면 껍질 안
        inside = np.max(px @ hull.equations[:, :2].T + hull.equations[:, 2], axis=1) <= 0.0
    except QhullError:
        # 표면점이 일직선 등으로 껍질을 만들 수 없으면 모든 껍질 점을 후보로 둔다
        inside = np.zeros(len(X), bool)
    F = X[(cx > 0) & ~inside]  # 틀 후보(축 쪽 반구의 점만)
    out.n_candidates = int(len(F))
    if len(F) < params.min_inliers:
        out.reason = "too few frame candidates"
        return out

    # 3. 테두리 제약을 둔 RANSAC 원: 세 점으로 원을 만들고, 제약을 통과한 원 중 inlier가 가장 많은 것
    best, best_n = None, 0
    for _ in range(params.ransac_iter):
        c3 = _circle3(F[rng.choice(len(F), 3, replace=False)])
        if c3 is None:
            continue
        B, n, r = c3
        ok, _ = _rim_ok(B, n, r, C, R, params, Gu)
        if not ok:
            continue
        k = int(np.sum(_circle_dist(F, B, n, r) <= params.inlier))
        if k > best_n:
            best, best_n = (B, n, r), k
    if best is None or best_n < params.min_inliers:
        out.reason = "no rim circle"
        return out

    # 4. 정제: TLS 평면을 맞춘 뒤 그 평면 안에서 대수적 원을 맞춘다(두 번 반복)
    B, n, r = best
    for _ in range(2):
        inl = F[_circle_dist(F, B, n, r) <= params.inlier]
        if len(inl) < 3:  # 다시 맞춘 원이 틀에서 벗어남: 평면·원을 맞출 점이 없음
            out.center, out.radius, out.n_inliers = B, r, int(len(inl))
            out.reason = "too few rim inliers"
            return out
        # 4-1) TLS 평면: 가장 작은 특이값 방향이 법선 n
        q = inl.mean(axis=0)
        n = np.linalg.svd(inl - q, full_matrices=False)[2][-1]
        # 4-2) 평면 좌표 (u, v)에서 대수적 원: u^2 + v^2 = 2 u0 u + 2 v0 v + c 의 선형 최소제곱,
        #      중심 (u0, v0), 반경^2 = c + u0^2 + v0^2
        e1, e2 = _basis(n)
        uv = np.c_[(inl - q) @ e1, (inl - q) @ e2]
        A = np.c_[2.0 * uv, np.ones(len(uv))]
        sol = np.linalg.lstsq(A, (uv**2).sum(axis=1), rcond=None)[0]
        B = q + sol[0] * e1 + sol[1] * e2
        r = float(np.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0)))
    # 정제한 원에 대해 같은 테두리 조건과 관측 조건을 다시 확인한다
    inl = F[_circle_dist(F, B, n, r) <= params.inlier]
    ok, tilt = _rim_ok(B, n, r, C, R, params, Gu)
    out.center, out.radius, out.n_inliers, out.axis_tilt_deg = B, r, int(len(inl)), tilt
    out.max_gap_deg = _max_gap_deg(inl, B, n)
    out.frame_points = inl
    if not ok:
        out.reason = "refined circle is not a rim of this sphere"
        return out
    if out.n_inliers < params.min_inliers:
        out.reason = "too few rim inliers"
        return out
    if out.max_gap_deg > params.max_gap_deg:
        out.reason = "rim seen on less than half its circumference"
        return out
    # 5. 반사 영역: 여백만큼 줄인 반경 w로 반각 alpha = arcsin(w/R)
    w = r - params.margin
    if w <= 0:
        out.reason = "margin larger than the rim"
        return out
    v = (B - C) / np.linalg.norm(B - C)
    out.axis, out.alpha, out.ok = v, float(np.arcsin(min(1.0, w / R))), True
    return out


__all__ = ["RegionParams", "RegionEstimate", "estimate_region"]
