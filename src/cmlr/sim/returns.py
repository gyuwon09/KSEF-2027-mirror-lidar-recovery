"""귀환 모델, 검출, Ouster 방식 Dual Return 합성(충실도 L2, 설계서 §7.4).

*가정*으로 표시한 값은 모두 설계상의 가상 조건(설계서 §7.1 원칙 3)이며 민감도 실험에서
바꾸어 본다. 이 값들은 모든 결과와 함께 기록한다.

신호 모델(상대 단위, K = 1)
-------------------------------------
* 확산 반사면의 직접 귀환          S = ρ cosθ / r²
* 거울을 거친 귀환(반사 오류점)    S = ρ_s ρ cosθ / (t1 + t2)² · G
* 거울 표면 귀환, 모델 A           S = κ_A · S_th   (θ_i ≤ θ_max일 때, 확률 p_dir)
* 거울 표면 귀환, 모델 B           S = ρ_m cosθ_i / t1²
* 투과면(E4 대조 장면): 유리는 거울 표면처럼(모델 A/B) 귀환하고, 나뭇잎은 ρ = 피복률·ρ_leaf인
  확산 반사면처럼 귀환한다. 그 뒤의 물체는 편도 투과율 T로 S = T² ρ cosθ / (t1 + t2)²를
  돌려주며, 실제 위치에 찍힌다.

(여기서 ρ, ρ_s, ρ_m은 반사율이며 측정 거리 ρ와는 다른 기호이다.)

G는 볼록거울의 발산 계수이다(설계서 §7.4). 거울이 만드는 수신부의 허상은 축소되므로,
물체 쪽에서 본 수신 입체각이 평면거울을 거칠 때보다 작아진다. G는 비스듬한 입사에 대한
Coddington 식을 따른다(:func:`divergence_factor` 참고). 평면거울에서는 G = 1이다.

검출: S + N(0, σ_S) > S_th이면 귀환을 검출한 것으로 본다. 두 상수는 OS1 Rev6 데이터시트의
두 검출점(반사율 10 % Lambertian 표적, 수직 입사에서 45 m 검출 확률 90 %, 55 m 검출 확률 50 %)으로
정하며, 그 결과 S_th = 0.1/55², σ_S = (0.1/45² - S_th)/Φ⁻¹(0.9) ≈ 0.385 S_th이다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum

import numpy as np
from scipy.special import ndtri

from ..scene.primitives import Foliage, MirrorPart, PlaneMirror, Scene, SphereMirror
from ..sensor.ouster_model import OusterOS1
from .raytrace import RayKind, TraceResult


class ReturnType(IntEnum):
    """귀환 하나의 정답 종류(평가용이며 알고리즘에는 주지 않는다)."""

    NONE = 0
    DIRECT = 1  # 직접 본 확산 반사면(거울 뒷면·프레임 포함)
    MIRROR_SURFACE = 2  # 거울 앞면 자체(거울 표면 귀환, 가까운 귀환점 "G")
    GHOST = 3  # 거울을 거쳐 도달한 물체가 거울 뒤에 기록된 점(반사 오류점 P′)
    FALSE_ALARM = 4  # 오검출
    TRANSMIT_SURFACE = 5  # 물체 앞의 유리면 또는 나뭇잎(E4 대조 장면)


@dataclass(frozen=True)
class DetectionCalibration:
    """데이터시트의 두 검출점으로 보정한 문턱값 검출기."""

    ref_reflectivity: float = 0.10  # 기준 표적 반사율(10 % Lambertian)
    range_p90: float = 45.0  # m, 검출 확률 90 %가 되는 거리
    range_p50: float = 55.0  # m, 검출 확률 50 %가 되는 거리

    @property
    def threshold(self) -> float:
        """검출 문턱값 S_th. 검출 확률 50 % 지점의 신호와 같다."""
        return self.ref_reflectivity / self.range_p50**2

    @property
    def sigma(self) -> float:
        """신호 잡음의 표준편차 σ_S. 45 m에서 검출 확률이 90 %가 되도록 정한다."""
        s90 = self.ref_reflectivity / self.range_p90**2
        return (s90 - self.threshold) / float(ndtri(0.9))

    def probability(self, signal: np.ndarray) -> np.ndarray:
        """신호 S(상대 단위)인 귀환의 검출 확률 Φ((S - S_th)/σ_S)."""
        from scipy.special import ndtr

        return ndtr((np.asarray(signal) - self.threshold) / self.sigma)


@dataclass(frozen=True)
class ReturnModel:
    """귀환 신호와 측정 거리 생성에 쓰는 모델 매개변수(설계서 §7.4)."""

    surface_model: str = "A"  # "A", "B" 또는 "none"  (설계서 §7.4)
    theta_max_deg: float = 10.0  # 모델 A의 최대 입사각, 가정
    p_dir: float = 1.0  # 모델 A에서 θ_max 안쪽의 검출 확률, 가정
    kappa_A: float = 20.0  # 모델 A 신호(S_th 단위), 가정(귀환 순서만 정한다)
    rho_m: float = 0.02  # 모델 B의 거울 표면 확산 반사율, 가정
    rho_s: float = 0.90  # 865 nm에서 거울의 정반사율, 가정
    use_divergence: bool = True  # 볼록거울 발산 계수 G 적용 여부
    min_separation: float = 0.5  # m, 이보다 가까운 두 귀환은 하나로 합쳐짐(가정, 공개값 없음)
    false_alarm_rate: float = 1e-4  # 빔당 오검출 확률, 데이터시트
    false_alarm_max_range: float = 120.0  # m, 오검출 거리를 뽑는 상한
    outlier_rate: float = 0.0  # 검출된 귀환당 추가 큰 거리 오차(이상치) 확률
    outlier_scale: float = 1.0  # m, 이상치는 ±scale 균일 분포
    range_noise: bool = True  # 데이터시트 거리 정밀도에 따른 측정 거리 잡음 적용 여부
    # 가정(기본값은 끔): 데이터시트 정밀도는 반사율 10 % 표적 기준이다. 더 약한 귀환에는
    # σ_r · sqrt(S_10%(r)/S)를 쓴다. 즉 시간 지터 ∝ 1/sqrt(SNR)이다. 데이터시트 값보다
    # 좋아지지는 않는다. 강건성 실험(E5)에서 쓴다.
    snr_scaled_precision: bool = False
    quantization: float = 0.001  # m (거리 필드가 mm 단위이므로)

    def as_dict(self) -> dict:
        """결과 기록용 딕셔너리로 바꾼다."""
        return asdict(self)


@dataclass
class DualReturnFrame:
    """센서가 내보내는 모양 그대로의 한 프레임: 빔당 귀환 2개, 강한 것이 먼저 온다.

    ``range_mm``는 보고 측정 거리(빔 원점에서의 경로 + |n|)이고 0은 귀환 없음이다.
    ``signal``은 검출 문턱값 S_th 단위이다. ``reflectivity``는 겉보기 반사율 S·r²이다
    (수직 입사 Lambertian 직접 귀환을 가정한다).
    ``gt_type`` / ``gt_point``는 정답이며 알고리즘에 주어서는 안 된다.
    """

    origins: np.ndarray  # (H, W, 3) 빔 원점 [m]
    dirs: np.ndarray  # (H, W, 3) 빔 단위 방향벡터
    range_offset: float  # |n| [m]
    range_mm: np.ndarray  # (2, H, W) int64 [mm]
    signal: np.ndarray  # (2, H, W) S_th 단위
    reflectivity: np.ndarray  # (2, H, W)
    gt_type: np.ndarray  # (2, H, W) ReturnType
    gt_point: np.ndarray  # (2, H, W, 3) 귀환이 물리적으로 나온 위치(표면 귀환이면 M, 반사 오류점이면 P)
    gt_path: np.ndarray  # (2, H, W) 잡음 없는 편도 경로 길이 [m]

    @property
    def valid(self) -> np.ndarray:
        """(2, H, W) 귀환이 있는 칸의 마스크."""
        return self.range_mm > 0

    def path_length(self) -> np.ndarray:
        """빔 원점에서 잰 측정 편도 경로 ρ [m]. 귀환이 없으면 NaN이다."""
        r = self.range_mm / 1000.0 - self.range_offset
        return np.where(self.valid, r, np.nan)

    def points(self) -> np.ndarray:
        """(2, H, W, 3) 측정점 S + ρ d. 귀환이 없으면 NaN이다."""
        return self.origins[None] + self.path_length()[..., None] * self.dirs[None]


# ---------------------------------------------------------------------------
def _reflectivity(scene: Scene, idx: np.ndarray, part: np.ndarray) -> np.ndarray:
    """물체 인덱스 ``idx``와 부위 ``part``에 해당하는 확산 반사율을 빔마다 찾는다(없으면 0)."""
    out = np.zeros(idx.shape)
    for k, obj in enumerate(scene.objects):
        sel = idx == k
        if not sel.any():
            continue
        if isinstance(obj, (SphereMirror, PlaneMirror)):
            out[sel] = obj.material_for(part[sel])  # 거울은 부위(뒷면, 프레임 등)마다 재질이 다름
        elif isinstance(obj, Foliage):
            out[sel] = obj.leaf_reflectivity
        else:
            out[sel] = obj.material.reflectivity
    return out


def divergence_factor(t1: np.ndarray, t2: np.ndarray, radius: np.ndarray,
                      incidence_rad: np.ndarray | float = 0.0) -> np.ndarray:
    """비스듬한 입사를 고려한 볼록거울 계수 G(Coddington 식, 설계서 §7.4).

    입사각 θ로 구면에 맞으면 초점거리는 f_t = (R/2)cosθ(자오면), f_s = (R/2)/cosθ(구결면)이다.
    각 면에서 수신부의 허상은 거울 뒤 s_i = t1 f_i/(t1 + f_i)에 생기고 배율은 m_i = f_i/(t1 + f_i)이므로
        G = m_t m_s (t1 + t2)² / ((t2 + s_t)(t2 + s_s))
    이다. θ = 0이면 근축 식 m²(t1 + t2)²/(t2 + s)², s = t1 R/(R + 2t1)이 되고,
    R = inf이면 1(평면거울)이 된다. 광선 추적으로 구한 야코비안과 대조해 검증했다(테스트).

    인자:
        t1, t2: 센서–거울 거리, 거울–물체 거리 [m]
        radius: 곡률반경 R [m]. 구면거울이 아니면 inf
        incidence_rad: 반사 지점 M에서의 입사각 θ [rad]
    """
    radius = np.asarray(radius, float)
    finite = np.isfinite(radius)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.cos(incidence_rad)
        Rf = np.where(finite, radius, 1.0)  # inf 자리는 임시값 1로 계산하고 마지막에 G = 1로 덮어씀
        G = (t1 + t2) ** 2
        for f in (Rf * c / 2.0, Rf / (2.0 * c)):  # 자오면(tangential), 구결면(sagittal)
            # m_i / (t2 + s_i)를 곱함
            G = G * (f / (t1 + f)) / (t2 + t1 * f / (t1 + f))
    return np.where(finite, G, 1.0)


def compose_returns(scene: Scene, tr: TraceResult, model: ReturnModel = ReturnModel(),
                    rng: np.random.Generator | None = None, lidar: OusterOS1 | None = None,
                    calib: DetectionCalibration = DetectionCalibration()) -> DualReturnFrame:
    """한 프레임의 기하 추적 결과를 Ouster와 같은 형식의 Dual Return 프레임으로 바꾼다.

    빔마다 후보 귀환(거울 표면·투과면, 물체, 오검출)의 신호를 계산하고, 검출·거리 잡음·양자화를
    적용한 뒤, 분리할 수 없는 귀환을 합치고 강한 순서로 2개를 남긴다.
    """
    rng = rng if rng is not None else np.random.default_rng()
    lidar = lidar or OusterOS1()
    # 거리 영상 (H, W)를 빔 N = H·W개로 펼친다.
    H, W = tr.shape
    N = H * W
    f = lambda a: a.reshape((N,) + a.shape[2:])  # noqa: E731
    kind, t1, t2 = f(tr.kind), f(tr.t1), f(tr.t2)
    obj1, part1, obj2, part2 = f(tr.obj1), f(tr.part1), f(tr.obj2), f(tr.part2)
    d, n1, n2, r = f(tr.dirs), f(tr.normal1), f(tr.normal2), f(tr.refl_dir)
    origin = f(tr.origins)
    thr, sig_S = calib.threshold, calib.sigma

    # 후보 칸: 0 = 거울 표면(투과면), 1 = 물체(직접 귀환 또는 반사 오류점), 2 = 오검출
    K = 3
    path = np.full((K, N), np.nan)  # (K, N) 편도 경로 길이 [m]
    S = np.zeros((K, N))  # (K, N) 신호(상대 단위)
    typ = np.zeros((K, N), int)  # (K, N) ReturnType
    pt = np.full((K, N, 3), np.nan)  # (K, N, 3) 정답 위치
    forced = np.zeros((K, N), bool)  # 모델 A: 검출 여부를 문턱값이 아니라 p_dir로 정함

    # 1) 확산 반사면의 직접 귀환
    direct = kind == RayKind.DIRECT
    cos1 = np.abs(np.sum(d * n1, axis=1))  # 첫 교점에서의 cos(입사각)
    rho1 = _reflectivity(scene, obj1, part1)
    path[1, direct] = t1[direct]
    with np.errstate(divide="ignore", invalid="ignore"):
        S[1, direct] = (rho1 * cos1 / t1**2)[direct]
    typ[1, direct] = ReturnType.DIRECT
    pt[1, direct] = (origin + t1[:, None] * d)[direct]

    # 2) 거울 앞면(과 유리): 거울 표면 귀환과 반사 오류점
    glass = (part1 == MirrorPart.GLASS) & (obj1 >= 0)
    front = ((part1 == MirrorPart.FRONT) & (obj1 >= 0)) | glass
    radius = np.full(N, np.inf)  # 빔별 곡률반경 R. 구면거울이 아니면 inf(G = 1)
    for k, obj in enumerate(scene.objects):
        if isinstance(obj, SphereMirror):
            radius[front & (obj1 == k)] = obj.radius
    M = origin + np.nan_to_num(t1)[:, None] * d  # 반사 지점 M(첫 교점)
    inc = np.degrees(np.arccos(np.clip(cos1, -1.0, 1.0)))  # 입사각 [deg]
    if model.surface_model == "A":
        # 수직에 가까운 입사에서만 일정 확률로 강한 귀환이 생긴다고 본다.
        ok = front & (inc <= model.theta_max_deg) & (rng.random(N) < model.p_dir)
        S[0, ok] = model.kappa_A * thr
        forced[0, ok] = True
    elif model.surface_model == "B":
        # 거울 표면의 약한 확산 반사(반사율 ρ_m)로 본다. 검출은 문턱값으로 정한다.
        ok = front
        S[0, ok] = (model.rho_m * cos1 / t1**2)[ok]
    elif model.surface_model == "none":
        ok = np.zeros(N, bool)
    else:
        raise ValueError(f"unknown surface model {model.surface_model!r}")
    path[0, ok] = t1[ok]
    typ[0, ok] = np.where(glass[ok], ReturnType.TRANSMIT_SURFACE, ReturnType.MIRROR_SURFACE)
    pt[0, ok] = M[ok]

    # 3) 나뭇잎(부분 피복): 칸 0에 약한 확산 반사 귀환
    leaf = (part1 == MirrorPart.LEAF) & (obj1 >= 0)
    if leaf.any():
        path[0, leaf] = t1[leaf]
        with np.errstate(divide="ignore", invalid="ignore"):
            S[0, leaf] = (rho1 * cos1 / t1**2)[leaf]
        typ[0, leaf] = ReturnType.TRANSMIT_SURFACE
        pt[0, leaf] = M[leaf]

    # 4) 투과면 바로 뒤의 물체: 실제 위치에 찍히는 정상 점(왕복 투과로 신호가 T²배)
    behind = kind == RayKind.TRANSMIT_OBJECT
    if behind.any():
        T = scene.transmission(obj1)  # 편도 투과율
        cos2b = np.abs(np.sum(d * n2, axis=1))
        rho2b = _reflectivity(scene, obj2, part2)
        with np.errstate(invalid="ignore"):
            Sb = T**2 * rho2b * cos2b / (t1 + t2) ** 2
        path[1, behind] = (t1 + t2)[behind]
        S[1, behind] = Sb[behind]
        typ[1, behind] = ReturnType.DIRECT
        pt[1, behind] = (origin + (t1 + t2)[:, None] * d)[behind]

    # 5) 거울을 거친 물체 귀환: 반사 오류점 P′(정답 위치는 실제 물체 위치 P = M + t2 r)
    ghost = kind == RayKind.MIRROR_OBJECT
    if ghost.any():
        cos2 = np.abs(np.sum(r * n2, axis=1))  # 물체에서의 cos(입사각), 반사 광선 기준
        rho2 = _reflectivity(scene, obj2, part2)
        G = (divergence_factor(t1, t2, radius, np.radians(inc)) if model.use_divergence
             else np.ones(N))
        with np.errstate(invalid="ignore"):
            Sg = model.rho_s * rho2 * cos2 / (t1 + t2) ** 2 * G
        path[1, ghost] = (t1 + t2)[ghost]
        S[1, ghost] = Sg[ghost]
        typ[1, ghost] = ReturnType.GHOST
        pt[1, ghost] = (M + t2[:, None] * r)[ghost]

    # 6) 오검출: 빔마다 확률 false_alarm_rate로 임의 거리에 문턱값 바로 위 신호를 만든다.
    fa = rng.random(N) < model.false_alarm_rate
    path[2, fa] = rng.uniform(lidar.min_range, model.false_alarm_max_range, fa.sum())
    S[2, fa] = thr + np.abs(rng.normal(0.0, sig_S, fa.sum()))
    typ[2, fa] = ReturnType.FALSE_ALARM
    pt[2, fa] = (origin + path[2][:, None] * d)[fa]
    forced[2, fa] = True

    # 7) 검출: 측정 신호 = S + N(0, σ_S). forced 칸은 잡음 없이 검출로 확정한다.
    exists = typ != ReturnType.NONE
    S_meas = np.where(forced, S, S + rng.normal(0.0, sig_S, S.shape))
    det = exists & (forced | (S_meas > thr))

    # 8) 측정 거리: 잡음, 이상치, 양자화, 최소 측정 거리
    reported_true = path + lidar.range_offset
    meas = path.copy()
    if model.range_noise:
        sigma_r = lidar.range_precision(np.nan_to_num(reported_true))
        if model.snr_scaled_precision:
            # 10 % 표적 신호 대비 비율. 1보다 작으면(더 강한 귀환) 1로 잘라 데이터시트 값보다 좋아지지 않게 한다.
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = (calib.ref_reflectivity / np.nan_to_num(reported_true, nan=1.0) ** 2) / S
            sigma_r = sigma_r * np.sqrt(np.clip(np.nan_to_num(ratio, nan=1.0, posinf=1.0), 1.0, None))
        meas = meas + rng.normal(0.0, 1.0, meas.shape) * sigma_r
    if model.outlier_rate > 0:
        out = det & (rng.random(meas.shape) < model.outlier_rate)
        meas = meas + out * rng.uniform(-model.outlier_scale, model.outlier_scale, meas.shape)
    reported = meas + lidar.range_offset
    if model.quantization > 0:
        reported = np.round(reported / model.quantization) * model.quantization
    det &= reported >= lidar.min_range

    # 9) 수신부가 구별할 수 없는(min_separation보다 가까운) 귀환을 합친다(더 강한 쪽만 남김).
    # 경로 순으로 정렬해 이웃한 쌍을 비교하며, 한 번 지운 뒤 새로 이웃이 된 쌍도 보도록 K-1번 반복한다.
    for _ in range(K - 1):
        order = np.argsort(np.where(det, path, np.inf), axis=0)
        p_sorted = np.take_along_axis(np.where(det, path, np.inf), order, 0)
        for a in range(K - 1):
            ia, ib = order[a], order[a + 1]
            cols = np.arange(N)
            both = det[ia, cols] & det[ib, cols]
            with np.errstate(invalid="ignore"):
                close = both & (np.abs(p_sorted[a + 1] - p_sorted[a]) < model.min_separation)
            weaker = np.where(S_meas[ia, cols] >= S_meas[ib, cols], ib, ia)
            det[weaker[close], cols[close]] = False

    # 10) 가장 강한 귀환 2개를 강한 순서로 남긴다(Ouster 기본 귀환 순서).
    key = np.where(det, S_meas, -np.inf)
    order = np.argsort(-key, axis=0)[:2]  # (2, N) 선택된 후보 칸 번호
    take = lambda a: np.take_along_axis(a, order, 0)  # noqa: E731
    sel_det = take(det)
    rng_mm = np.where(sel_det, np.round(take(reported) * 1000.0), 0).astype(np.int64)
    sig = np.where(sel_det, take(S_meas) / thr, 0.0)
    refl = np.where(sel_det, take(S_meas) * take(np.nan_to_num(reported)) ** 2, 0.0)  # 겉보기 반사율 S·r²
    gtt = np.where(sel_det, take(typ), ReturnType.NONE)
    gtp = np.where(sel_det[..., None], np.take_along_axis(pt, order[..., None], 0), np.nan)
    gpath = np.where(sel_det, take(path), np.nan)

    # (2, N, ...) -> (2, H, W, ...)
    g = lambda a: a.reshape((2, H, W) + a.shape[2:])  # noqa: E731
    return DualReturnFrame(origins=tr.origins, dirs=tr.dirs, range_offset=tr.range_offset,
                           range_mm=g(rng_mm), signal=g(sig), reflectivity=g(refl), gt_type=g(gtt),
                           gt_point=g(gtp), gt_path=g(gpath))
