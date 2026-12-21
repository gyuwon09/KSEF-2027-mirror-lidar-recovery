"""Dual Return 후보로부터의 구면 추정(설계서 §6.2–6.4, §6.7).

    Dual Return 분류 -> 거울 표면 후보 G에 DBSCAN -> 군집별 Sphere RANSAC
    -> 구면 피팅(선형 -> 직교거리 -> 빔 거리 잔차, 본 연구 제안)
    -> 단일 귀환 보강 -> 다시 피팅

결과는 구면과, 그 구면을 맞추는 데 쓴 표면점 집합이다. 이 추정을 실제로 써도 될 만큼
정보가 충분한지는 따로 판정한다(``sufficiency.py``, 설계서 §6.5).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

from ..preprocessing import Observations, ReturnSplit, split_returns
from .clustering import dbscan
from .edge_filter import edge_band_keep
from .sphere_fit import SphereFit, fit_sphere_geometric, fit_sphere_linear, fit_sphere_ray, ray_sphere_t1_smooth
from .sphere_ransac import RansacResult, ransac_sphere

ESTIMATORS = ("linear", "odr", "ray")  # "ray"가 본 연구의 제안 추정법이다(설계서 §6.7)


@dataclass(frozen=True)
class PipelineParams:
    """센서 모형에서 미리 정한 임계값(평가용 데이터로 조정하지 않는다).

    tau              후보로 볼 Dual Return 거리 차 [m]. 두 귀환이 분리되는 최소 거리로 가정한
                     값과 같다(0.5 m, 설계서 U10)
    dbscan_eps       0.3 m: 4 m 거리에서 수직 빔 간격(1.45°) 약 3개에 해당한다
    eps_s            데이터시트 거리 정밀도의 3 sigma(1–20 m에서 sigma = 1 cm)
    eps_r            5 sigma, 3분류의 허용 오차(설계서 §6.11)
    hull_margin_deg  단일 귀환은 후보점의 각도 볼록 껍질 경계보다 이만큼 안쪽에 있어야 한다.
                     테두리 프레임은 거울 캡 바깥 0–0.8°에서 시작하고, 추정 중심을 기준으로
                     만든 껍질은 R = 1 m에서 중심 오차 1 cm당 약 0.6° 움직이기 때문이다
    edge_filter      테두리 빔 필터 사용 여부(``edge_filter.py``, 실험 E5 §6). 기본값 False는
                     E0–E5 결과와 같은 처리이다
    beam_exit_diameter, beam_divergence_deg
                     빔 크기(OS1 Rev6 데이터시트 반치폭: 9.5 mm, 0.18°, 가정값)
    edge_footprint_scale
                     발자국 지름 배율(1 = 반치폭)
    col_spacing_deg, row_spacing_deg
                     열 간격 360°/1024, 행 간격 45°/31(32채널을 ±22.5°에 고르게 둔다고 가정, U3)
    """

    tau: float = 0.5  # [m]
    dbscan_eps: float = 0.3  # [m]
    dbscan_min_pts: int = 3
    eps_s: float = 0.03  # [m]
    ransac_iter: int = 500
    r_max: float = 50.0  # RANSAC에서 받아들이는 최대 반경 [m]; 거의 평면인 군집의 거대 구면 배제
    augment_singles: bool = True
    hull_margin_deg: float = 1.0  # [°]
    eps_r: float = 0.05  # [m]
    edge_filter: bool = False
    beam_exit_diameter: float = 9.5e-3  # [m]
    beam_divergence_deg: float = 0.18  # [°]
    edge_footprint_scale: float = 1.0
    col_spacing_deg: float = 360.0 / 1024  # [°]
    row_spacing_deg: float = 45.0 / 31  # [°]

    def as_dict(self) -> dict:
        """매개변수를 dict로 돌려준다(실험 기록용)."""
        return asdict(self)


@dataclass
class SphereEstimate:
    """구면 추정 결과와 각 단계의 점 수. ``ok``가 False면 ``reason``에 실패 이유가 있다."""

    ok: bool
    reason: str = ""
    fits: dict = field(default_factory=dict)  # 추정법 이름 -> SphereFit | None
    n_candidates: int = 0  # Dual Return 후보 빔 수(테두리 빔 필터를 쓰면 필터 뒤의 수)
    n_edge_removed: int = 0  # 테두리 빔 필터가 뺀 후보 수
    n_clusters: int = 0  # DBSCAN 군집 수
    n_ransac_inliers: int = 0  # 고른 군집의 RANSAC inlier 수
    n_augmented: int = 0  # 단일 귀환 보강으로 더한 빔 수
    surface_beams: np.ndarray | None = None  # 최종 표면점 집합의 빔 번호
    surface_rho: np.ndarray | None = None  # 그 빔들의 측정 거리 [m]


# ----- 단계별 함수 ------------------------------------------------------------------------------
def _largest_ransac_sphere(G: np.ndarray, params: PipelineParams, rng: np.random.Generator):
    """후보점에 DBSCAN을 적용하고, 점이 4개 이상인 군집마다 RANSAC을 돌린다. inlier가 가장
    많은 구면을 고른다. (군집 수, (군집의 점 번호, RansacResult) 또는 None)을 돌려준다."""
    labels = dbscan(G, params.dbscan_eps, params.dbscan_min_pts)
    clusters = [np.flatnonzero(labels == k) for k in range(labels.max() + 1)]
    best: tuple[np.ndarray, RansacResult] | None = None
    for idx in clusters:
        if idx.size < 4:  # 구면을 정하는 최소 점 수
            continue
        rr = ransac_sphere(G[idx], params.eps_s, rng, params.ransac_iter, params.r_max)
        if rr is not None and (best is None or rr.inliers.sum() > best[1].inliers.sum()):
            best = (idx, rr)
    return len(clusters), best


def fit_all_estimators(S: np.ndarray, d: np.ndarray, rho: np.ndarray, init: tuple[np.ndarray, float]) -> dict:
    """선형 피팅, 그 결과에서 출발한 직교거리 피팅, 다시 그 결과에서 출발한 빔 거리 잔차 피팅을
    차례로 수행한다(설계서 §6.7의 세 단계).

    인자:
        S, d: (N, 3) 표면점 빔의 원점 [m]과 단위 방향
        rho: (N,) 표면점의 측정 거리 [m]
        init: 앞 단계가 실패했을 때 쓸 초기값 (C, R)(보통 RANSAC 구면)
    반환:
        {"linear", "odr", "ray"} -> SphereFit 또는 None(실패)
    """
    X = S + rho[:, None] * d  # (N, 3) 표면점 G [m]
    fits: dict[str, SphereFit | None] = {}
    # 1) 선형 최소제곱(§4.4). 공분산은 계산하지 않는다.
    try:
        C, R, _ = fit_sphere_linear(X)
        fits["linear"] = SphereFit(C, R, float("nan"), None, True, len(X))
        start = (C, R)
    except ValueError:
        fits["linear"] = None
        start = init
    # 2) 직교거리 최소제곱(LM)
    try:
        fits["odr"] = fit_sphere_geometric(X, init=start)
    except (ValueError, np.linalg.LinAlgError):
        fits["odr"] = None
    # 3) 빔 거리 잔차 MLE: 가장 최근에 성공한 단계의 결과에서 출발한다.
    base = fits["odr"] or fits["linear"]
    s0 = (base.center, base.radius) if base is not None else init
    try:
        fits["ray"] = fit_sphere_ray(S, d, rho, s0)
    except (ValueError, np.linalg.LinAlgError):
        fits["ray"] = None
    return fits


def inside_angular_hull(G: np.ndarray, X: np.ndarray, C: np.ndarray, margin_deg: float = 0.0) -> np.ndarray:
    """C에서 본 점 X의 방향이 G의 방향들이 이루는 볼록 껍질 안에 있으면 True를 돌려준다.

    방향은 G의 평균 방향에서의 접평면에 심사 투영(gnomonic projection)해 2차원에서 비교한다.
    껍질 경계에서 ``margin_deg``(투영 평면에서 근사한 각도) 이상 안쪽이어야 True이다.

    인자:
        G: (M, 3) 기준 점(거울 표면 후보) [m]
        X: (K, 3) 판정할 점 [m]
        C: (3,) 추정 구면 중심 [m]
    반환:
        (K,) bool
    """
    # 1) G의 평균 방향 a와 그에 수직인 정규직교 기저 e1, e2를 만든다.
    u = (G - C) / np.linalg.norm(G - C, axis=1, keepdims=True)
    a = u.mean(axis=0)
    a /= np.linalg.norm(a)
    # a와 거의 평행하지 않은 축을 골라 외적한다(수치적으로 안정한 기저).
    e1 = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)

    # 2) 심사 투영: 단위 방향 w를 a에 수직인 평면(a·x = 1)으로 보낸다. c > 0이 앞쪽 반구이다.
    def project(V):
        w = (V - C) / np.linalg.norm(V - C, axis=1, keepdims=True)
        c = w @ a
        return np.c_[(w @ e1) / c, (w @ e2) / c], c > 0

    pg, _ = project(G)
    px, front = project(X)
    # 3) 투영된 G로 2차원 볼록 껍질을 만든다. 퇴화(일직선 등)하면 아무 점도 받지 않는다.
    try:
        hull = ConvexHull(pg)
    except QhullError:
        return np.zeros(len(X), bool)
    # 4) hull.equations: 안쪽이면 n·x + b <= 0 (n은 단위벡터). depth = 가장 가까운 변까지의 거리
    depth = -np.max(px @ hull.equations[:, :2].T + hull.equations[:, 2], axis=1)
    # 투영 평면에서의 거리 tan(θ)를 각도 여백과 비교한다(투영 중심 근처에서 근사).
    return front & (depth >= np.tan(np.radians(margin_deg)))


def _single_returns_on_sphere(obs: Observations, split: ReturnSplit, G_inliers: np.ndarray,
                              ref: SphereFit, params: PipelineParams) -> np.ndarray:
    """표면점 집합에 더할 단일 귀환 빔을 고른다(단일 귀환 보강, 설계서 §6.2).

    조건은 세 가지이다. (1) 현재 구면 위에 있다(|rho - t1| <= eps_s). (2) 후보 군집에 가깝다.
    (3) 추정 중심에서 본 후보점들의 각도 볼록 껍질 안쪽에 있다. Dual Return 후보는 반사
    영역(거울 캡)에만 생기므로(테두리 프레임은 반사 오류점을 만들지 않는다), 껍질 조건이
    캡 바로 바깥에서 연장된 구면과 몇 cm 이내에 놓이는 테두리 프레임을 걸러 낸다.

    반환:
        (K,) 보강할 빔 번호
    """
    singles = np.flatnonzero(split.single)
    if not singles.size:
        return singles
    # (1) 현재 구면과 교차하고, 측정 거리가 앞쪽 교점 거리 t1과 eps_s 이내
    t1, miss = ray_sphere_t1_smooth(obs.S[singles], obs.d[singles], ref.center, ref.radius)
    on_sphere = (miss == 0) & (np.abs(split.rho_near[singles] - t1) <= params.eps_s)
    Xs = obs.points(split.rho_near)[singles]
    # (2) 가장 가까운 RANSAC inlier까지 dbscan_eps 이내(범위 밖이면 cKDTree가 inf를 돌려준다)
    near_cluster = cKDTree(G_inliers).query(Xs, distance_upper_bound=params.dbscan_eps)[0] < np.inf
    # (3) 각도 볼록 껍질 경계보다 hull_margin_deg 이상 안쪽
    inside = inside_angular_hull(G_inliers, Xs, ref.center, params.hull_margin_deg)
    return singles[on_sphere & near_cluster & inside]


# ----- 공개 진입점 ------------------------------------------------------------------------------
def estimate_sphere(obs: Observations, params: PipelineParams, rng: np.random.Generator) -> SphereEstimate:
    """관측값으로부터 거울 구면을 추정한다(설계서 §6.2–6.4, §6.7).

    인자:
        rng: RANSAC 표본 추출용 난수 생성기(재현성을 위해 호출한 쪽에서 시드를 정한다)
    """
    # 1) 가까운 귀환/먼 귀환 분류. Dual Return 빔의 가까운 귀환이 거울 표면 후보 G이다.
    split = split_returns(obs, params.tau)
    cand = np.flatnonzero(split.dual)
    n_removed = 0
    # 1b) 테두리 빔 필터(선택): 발자국이 후보 영역 경계를 넘을 수 있는 빔을 뺀다(edge_filter.py).
    if params.edge_filter and cand.size:
        if obs.image_shape is None:
            raise ValueError("edge_filter needs Observations.image_shape (use Observations.from_frames)")
        keep = edge_band_keep(split.dual, split.rho_near, obs.frame, obs.pixel, obs.image_shape,
                              params.beam_exit_diameter, params.beam_divergence_deg,
                              params.col_spacing_deg, params.row_spacing_deg, params.edge_footprint_scale)
        n_removed = int(cand.size - keep[cand].sum())
        cand = cand[keep[cand]]
    est = SphereEstimate(ok=False, n_candidates=int(cand.size), n_edge_removed=n_removed)
    if cand.size < 4:
        est.reason = "fewer than 4 dual-return candidates"
        return est

    # 2) 후보 -> 군집 -> RANSAC 구면(이상점 제거만 담당)
    G = obs.points(split.rho_near)[cand]  # (len(cand), 3) 후보 표면점 [m]
    est.n_clusters, best = _largest_ransac_sphere(G, params, rng)
    if best is None:
        est.reason = "no cluster with a RANSAC sphere"
        return est
    idx, rr = best
    beams = cand[idx[rr.inliers]]  # RANSAC inlier의 전체 빔 번호
    est.n_ransac_inliers = int(beams.size)
    rho = split.rho_near[beams]
    # 3) inlier로 세 추정법을 차례로 피팅한다.
    fits = fit_all_estimators(obs.S[beams], obs.d[beams], rho, (rr.center, rr.radius))

    # 4) 단일 귀환 보강 후 다시 피팅. 기준 구면은 제안 추정(ray), 실패 시 직교거리 결과를 쓴다.
    ref = fits.get("ray") or fits.get("odr")
    if params.augment_singles and ref is not None:
        add = _single_returns_on_sphere(obs, split, G[idx[rr.inliers]], ref, params)
        if add.size:
            beams = np.r_[beams, add]
            rho = np.r_[rho, split.rho_near[add]]
            fits = fit_all_estimators(obs.S[beams], obs.d[beams], rho, (ref.center, ref.radius))
            est.n_augmented = int(add.size)

    est.fits = fits
    est.surface_beams = beams
    est.surface_rho = rho
    # 하나라도 성공하면 ok. 어느 추정을 쓸지는 호출한 쪽이 정한다.
    est.ok = any(f is not None for f in fits.values())
    if not est.ok:
        est.reason = "all estimators failed"
    return est


__all__ = ["ESTIMATORS", "PipelineParams", "SphereEstimate", "estimate_sphere", "fit_all_estimators",
           "inside_angular_hull"]
