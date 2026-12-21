"""유한한 빔 단면과 파형 Dual Return(충실도 L3, 뷰어 장면 전용).

:mod:`cmlr.sim.returns`의 L2 모델은 모든 빔을 폭이 없는 광선으로 다룬다. 실제 OS1 빔은
유한한 지름으로 창을 떠나 퍼져 나가므로, 경계 근처에서는 빔 하나가 두 면에 걸쳐 떨어진다.
수신부는 두 면의 반향을 합친 파형을 본다.

* 두 면의 거리 차가 펄스 분리 거리(``min_separation``, 0.5 m)보다 작으면 하나의 봉우리로
  합쳐지고, 그 측정 거리는 두 면의 에너지 가중 평균이 된다("mixed pixel", 전경과 배경 사이
  허공에 찍히는 점).
* 거리 차가 그보다 크면 봉우리가 둘이 된다. 경계에서 생기는 Dual Return이다.

여기서는 빔마다 가우스 세기 분포에서 뽑은 ``n_sub``개의 부분 광선으로 나눈다. 부분 광선은
각각 L1 추적기로 추적하고 L2 신호 모델(직접 귀환, 거울 표면 귀환 A/B, 볼록거울 계수 G를 곱한
반사 오류점, 투과)을 적용한 뒤, 펄스 에너지 중 자기 몫만큼 가중한다. 한 빔의 반향들은 경로 길이로
묶는다(간격이 ``min_separation`` 이상이면 새 묶음). 각 묶음이 봉우리 하나이며, 에너지 합,
에너지 가중 측정 거리, 지배적인 귀환 종류의 정답 정보를 가진다. 검출, 거리 잡음, 양자화,
오검출, "강한 것 2개를 강한 순서로"는 L2를 그대로 따른다.

빔 매개변수(OS1 Rev6 데이터시트, 2021-12-18자 제3자 사본. 이전 사본에는 5 mm / 0.35°로
되어 있어 두 값 모두 가정으로 기록한다):
    출사 빔 지름 9.5 mm (FWHM), 발산각 0.18° (FWHM)
거리 r에서 빔 단면의 FWHM은 약 9.5 mm + r·0.18°이며, 8 m에서 3.5 cm이다.

이 모듈은 3D 뷰어 장면에서 쓴다. 실험 E0–E4는 L2를 쓴다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..geometry import normalize
from ..scene.primitives import Foliage, MirrorPart, PlaneMirror, Scene, SphereMirror
from ..sensor.ouster_model import OusterOS1, Pose, RayBundle
from .raytrace import RayKind, TraceResult, trace
from .returns import DetectionCalibration, DualReturnFrame, ReturnModel, ReturnType, divergence_factor

# 가우스 분포의 FWHM -> 표준편차 σ 변환 계수 1/(2√(2 ln 2)) ≈ 0.4247
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


@dataclass(frozen=True)
class BeamFootprint:
    """빔 단면 모델: 출사 지름과 발산각(FWHM), 부분 광선 표본 수."""

    divergence_fwhm_deg: float = 0.18  # 전체 발산각 [deg], 가정(데이터시트 사본)
    exit_diameter_fwhm: float = 0.0095  # m, 출사 빔 지름, 가정(데이터시트 사본)
    n_sub: int = 24  # 빔당 부분 광선 수
    r_max: float = 2.0  # 표본 반경. 반치 반경(half-maximum radius) 단위(약 2.4σ)

    def pattern(self) -> tuple[np.ndarray, np.ndarray]:
        """해바라기 배열 표본점(단위 = 반치 반경)과 정규화된 가우스 가중치를 돌려준다.

        해바라기(Vogel) 배열은 표본마다 같은 넓이를 맡으므로, 각 점의 가중치는 그 점의
        가우스 세기 값을 정규화한 것으로 충분하다.

        반환:
            xy: (n_sub, 2) 단면 좌표
            w: (n_sub,) 합이 1인 에너지 비율
        """
        k = np.arange(self.n_sub) + 0.5
        r = self.r_max * np.sqrt(k / self.n_sub)  # 넓이가 같도록 반경은 √k에 비례
        a = k * np.pi * (3.0 - np.sqrt(5.0))  # 황금각 ≈ 137.5°씩 회전
        xy = np.c_[r * np.cos(a), r * np.sin(a)]
        w = np.exp(-0.5 * (r / (2.0 * FWHM_TO_SIGMA)) ** 2)  # r = 1에서 반치 -> σ = 0.849
        return xy, w / w.sum()

    def as_dict(self) -> dict:
        """결과 기록용 딕셔너리로 바꾼다."""
        return asdict(self)


@dataclass
class FootprintTrace:
    """한 프레임의 중심 빔 추적 결과와 부분 광선별 추적 결과."""

    center: TraceResult  # 공칭 빔(센서가 측정점을 놓는 방향)
    subs: list  # 부분 광선마다 하나씩의 TraceResult
    weights: np.ndarray  # (n_sub,) 부분 광선별 에너지 비율


@dataclass
class FootprintFrame(DualReturnFrame):
    """L3 프레임. ``purity``는 봉우리 에너지 중 지배적인 출처, 즉 (귀환 종류, 물체) 한 쌍에서 온 몫이다
    (1 = 깨끗한 귀환, 1 미만 = mixed pixel). ``gt_type``, ``gt_point``, ``gt_path``는 그 지배적인
    출처를 나타낸다(그 출처에 속한 부분 광선들의 에너지 가중 평균)."""

    purity: np.ndarray = field(default=None)


def trace_footprint(scene: Scene, lidar: OusterOS1, pose: Pose, fp: BeamFootprint = BeamFootprint()) -> FootprintTrace:
    """한 프레임의 공칭 빔과 모든 부분 광선을 L1 추적기로 추적한다."""
    bundle = lidar.rays(pose)
    center = trace(scene, bundle)
    o, d = bundle.origins, bundle.dirs  # (H, W, 3) 빔 원점 [m], 단위 방향벡터
    # 빔에 수직인 단면 좌표축 (u, v)
    u = normalize(np.cross(d, np.array([0.0, 0.0, 1.0])))  # 수평 방향, 빔에 수직
    v = np.cross(u, d)
    xy, w = fp.pattern()
    half_angle = np.radians(fp.divergence_fwhm_deg) / 2.0  # 반치 반각 θ/2 [rad]
    half_ap = fp.exit_diameter_fwhm / 2.0  # 출사 반치 반경 D/2 [m]
    subs = []
    for x, y in xy:  # 부분 광선은 창에서 (x, y)·D/2만큼 떨어져 출발하고 (x, y)·θ/2만큼 퍼진다
        so = o + half_ap * (x * u + y * v)
        sd = normalize(d + np.tan(half_angle) * (x * u + y * v))
        subs.append(trace(scene, RayBundle(so, sd, bundle.range_offset)))
    return FootprintTrace(center, subs, w)


def _reflectivity(scene: Scene, idx: np.ndarray, part: np.ndarray) -> np.ndarray:
    """물체 인덱스 ``idx``와 부위 ``part``에 해당하는 확산 반사율을 빔마다 찾는다(없으면 0).

    :func:`cmlr.sim.returns._reflectivity`와 같지만, 부위별 반사율을 주는
    ``reflectivity_for``를 가진 물체도 처리한다.
    """
    out = np.zeros(idx.shape)
    for k, obj in enumerate(scene.objects):
        sel = idx == k
        if not sel.any():
            continue
        if isinstance(obj, (SphereMirror, PlaneMirror)):
            out[sel] = obj.material_for(part[sel])
        elif isinstance(obj, Foliage):
            out[sel] = obj.leaf_reflectivity
        elif hasattr(obj, "reflectivity_for"):
            out[sel] = obj.reflectivity_for(part[sel])
        else:
            out[sel] = obj.material.reflectivity
    return out


def _candidates(scene: Scene, tr: TraceResult, model: ReturnModel, thr: float, rng: np.random.Generator):
    """부분 광선 하나의 추적 결과에 L2 신호 모델을 적용한다.

    칸 0 = 거울 표면 / 나뭇잎, 칸 1 = 물체(직접 귀환, 반사 오류점, 유리 뒤 물체).
    :func:`cmlr.sim.returns.compose_returns`의 1)–5) 단계와 같은 식을 쓴다.

    반환:
        path: (2, N) 편도 경로 길이 [m], S: (2, N) 신호, typ: (2, N) ReturnType,
        pt: (2, N, 3) 정답 위치, src: (2, N) 귀환을 만든 물체 인덱스
    """
    N = tr.kind.size
    f = lambda a: a.reshape((N,) + a.shape[2:])  # noqa: E731
    kind, t1, t2 = f(tr.kind), f(tr.t1), f(tr.t2)
    obj1, part1, obj2, part2 = f(tr.obj1), f(tr.part1), f(tr.obj2), f(tr.part2)
    d, n1, n2, r, origin = f(tr.dirs), f(tr.normal1), f(tr.normal2), f(tr.refl_dir), f(tr.origins)
    path = np.full((2, N), np.nan)
    S = np.zeros((2, N))
    typ = np.zeros((2, N), int)
    pt = np.full((2, N, 3), np.nan)
    # 귀환을 만든 물체: 칸 0은 첫 교점의 물체, 칸 1은 반사·투과 뒤라면 두 번째 물체
    src = np.stack([obj1, np.where(np.isin(kind, [RayKind.MIRROR_OBJECT, RayKind.TRANSMIT_OBJECT]), obj2, obj1)])

    # 직접 귀환
    cos1 = np.abs(np.sum(d * n1, axis=1))
    rho1 = _reflectivity(scene, obj1, part1)
    direct = kind == RayKind.DIRECT
    path[1, direct] = t1[direct]
    with np.errstate(divide="ignore", invalid="ignore"):
        S[1, direct] = (rho1 * cos1 / t1**2)[direct]
    typ[1, direct] = ReturnType.DIRECT
    pt[1, direct] = (origin + t1[:, None] * d)[direct]

    # 거울 앞면·유리의 표면 귀환
    glass = (part1 == MirrorPart.GLASS) & (obj1 >= 0)
    front = ((part1 == MirrorPart.FRONT) & (obj1 >= 0)) | glass
    radius = np.full(N, np.inf)  # 구면거울이 아니면 inf(G = 1)
    for k, obj in enumerate(scene.objects):
        if isinstance(obj, SphereMirror):
            radius[front & (obj1 == k)] = obj.radius
    M = origin + np.nan_to_num(t1)[:, None] * d  # 반사 지점 M(첫 교점)
    inc = np.degrees(np.arccos(np.clip(cos1, -1.0, 1.0)))  # 입사각 [deg]
    if model.surface_model == "A":
        ok = front & (inc <= model.theta_max_deg) & (rng.random(N) < model.p_dir)
        S[0, ok] = model.kappa_A * thr
    elif model.surface_model == "B":
        ok = front
        S[0, ok] = (model.rho_m * cos1 / t1**2)[ok]
    else:
        ok = np.zeros(N, bool)
    path[0, ok] = t1[ok]
    typ[0, ok] = np.where(glass[ok], ReturnType.TRANSMIT_SURFACE, ReturnType.MIRROR_SURFACE)
    pt[0, ok] = M[ok]

    # 나뭇잎(부분 피복): 칸 0에 약한 확산 반사 귀환
    leaf = (part1 == MirrorPart.LEAF) & (obj1 >= 0)
    if leaf.any():
        path[0, leaf] = t1[leaf]
        with np.errstate(divide="ignore", invalid="ignore"):
            S[0, leaf] = (rho1 * cos1 / t1**2)[leaf]
        typ[0, leaf] = ReturnType.TRANSMIT_SURFACE
        pt[0, leaf] = M[leaf]

    # 투과면 바로 뒤의 물체: 실제 위치에 찍히는 정상 점(신호는 T²배)
    behind = kind == RayKind.TRANSMIT_OBJECT
    if behind.any():
        T = scene.transmission(obj1)
        cos2b = np.abs(np.sum(d * n2, axis=1))
        rho2b = _reflectivity(scene, obj2, part2)
        with np.errstate(invalid="ignore"):
            Sb = T**2 * rho2b * cos2b / (t1 + t2) ** 2
        path[1, behind] = (t1 + t2)[behind]
        S[1, behind] = Sb[behind]
        typ[1, behind] = ReturnType.DIRECT
        pt[1, behind] = (origin + (t1 + t2)[:, None] * d)[behind]

    # 거울을 거친 물체 귀환: 반사 오류점(정답 위치는 P = M + t2 r)
    ghost = kind == RayKind.MIRROR_OBJECT
    if ghost.any():
        cos2 = np.abs(np.sum(r * n2, axis=1))
        rho2 = _reflectivity(scene, obj2, part2)
        G = divergence_factor(t1, t2, radius, np.radians(inc)) if model.use_divergence else np.ones(N)
        with np.errstate(invalid="ignore"):
            Sg = model.rho_s * rho2 * cos2 / (t1 + t2) ** 2 * G
        path[1, ghost] = (t1 + t2)[ghost]
        S[1, ghost] = Sg[ghost]
        typ[1, ghost] = ReturnType.GHOST
        pt[1, ghost] = (M + t2[:, None] * r)[ghost]
    return path, np.nan_to_num(S), typ, pt, src


def compose_footprint(scene: Scene, ft: FootprintTrace, model: ReturnModel = ReturnModel(),
                      rng: np.random.Generator | None = None, lidar: OusterOS1 | None = None,
                      calib: DetectionCalibration = DetectionCalibration()) -> FootprintFrame:
    """빔마다 모든 부분 광선의 반향을 합친 파형에서 Dual Return 프레임을 만든다."""
    rng = rng if rng is not None else np.random.default_rng()
    lidar = lidar or OusterOS1()
    H, W = ft.center.shape
    N = H * W
    thr, sig_S = calib.threshold, calib.sigma

    # 1) 모든 부분 광선의 반향을 한 축으로 쌓는다: 각 배열 (C, N), C = 2·n_sub
    #    P: 경로 길이 [m], E: 에너지(신호 × 부분 광선 가중치), T: ReturnType, X: 정답 위치, O: 출처 물체
    P, E, T, X, O = [], [], [], [], []
    for tr, w in zip(ft.subs, ft.weights):
        p, s, t, x, o = _candidates(scene, tr, model, thr, rng)
        P.append(p), E.append(s * w), T.append(t), X.append(x), O.append(o)
    P, E, T, X, O = (np.concatenate(a) for a in (P, E, T, X, O))
    valid = (T != ReturnType.NONE) & np.isfinite(P) & (E > 0)
    C = len(P)

    # 2) 경로 길이로 묶기: 빔마다 반향을 경로 순으로 정렬하고, 앞 반향과의 간격이
    #    min_separation 이상인 곳에서 새 봉우리(묶음)를 시작한다.
    key = np.where(valid, P, np.inf)  # 무효 반향은 inf로 맨 뒤에 정렬
    order = np.argsort(key, axis=0)
    Ps, Es, Ts, Os = (np.take_along_axis(a, order, 0) for a in (key, np.where(valid, E, 0.0), T, O))
    Xs = np.take_along_axis(X, order[..., None], 0)
    vs = np.isfinite(Ps)
    gap = np.r_[np.ones((1, N), bool), np.diff(np.where(vs, Ps, 0.0), axis=0) >= model.min_separation]
    gid = np.cumsum(gap & vs, axis=0) - 1  # 빔 안에서의 묶음 번호(유효 반향만)
    beam = np.broadcast_to(np.arange(N), (C, N))
    sel = vs & (gid >= 0)
    flat = (gid * N + beam)[sel]  # 묶음의 평탄화 인덱스(묶음 번호 × N + 빔), (C, N) 배열에 대응
    e = Es[sel]
    Ecl = np.bincount(flat, e, C * N)  # 묶음별 에너지 합
    Pcl = np.bincount(flat, e * Ps[sel], C * N) / np.maximum(Ecl, 1e-300)  # 에너지 가중 평균 경로
    # 3) 봉우리마다 지배적인 출처: 에너지가 가장 큰 (귀환 종류, 물체) 쌍.
    # purity < 1이면 봉우리에 서로 다른 면이나 종류의 반향이 섞여 있다(mixed pixel).
    NK = 64  # 출처 키에서 물체 인덱스가 차지하는 자리 수. NK - 1은 "물체 없음"
    src_key = Ts[sel].astype(np.int64) * NK + np.where(Os[sel] >= 0, Os[sel], NK - 1)
    # (묶음, 출처) 쌍마다 에너지를 모은다.
    uk, inv = np.unique(flat.astype(np.int64) * (len(ReturnType) * NK) + src_key, return_inverse=True)
    e_src = np.bincount(inv, e)
    u_cl, u_key = uk // (len(ReturnType) * NK), uk % (len(ReturnType) * NK)
    best = np.zeros(C * N)  # 묶음별 최대 출처 에너지
    np.maximum.at(best, u_cl, e_src)
    win = np.flatnonzero(e_src >= best[u_cl])
    win = win[np.unique(u_cl[win], return_index=True)[1]]  # 봉우리마다 승자 하나(동률이면 첫 번째)
    dom_key = np.full(C * N, -1, np.int64)
    dom_key[u_cl[win]] = u_key[win]
    dom = np.where(dom_key >= 0, dom_key // NK, ReturnType.NONE)
    purity = best / np.maximum(Ecl, 1e-300)
    # 정답 위치·경로는 지배적인 출처에 속한 반향만으로 에너지 가중 평균한다.
    ed = np.where(src_key == dom_key[flat], e, 0.0)
    Xcl = np.stack([np.bincount(flat, ed * Xs[..., i][sel], C * N) for i in range(3)], axis=1)
    Xcl /= np.maximum(best, 1e-300)[:, None]
    gpath = np.bincount(flat, ed * Ps[sel], C * N) / np.maximum(best, 1e-300)

    # 묶음 결과를 (묶음 번호, 빔) = (C, N) 모양으로 되돌린다.
    shape = (C, N)
    Ecl, Pcl, dom, purity, gpath = (a.reshape(shape) for a in (Ecl, Pcl, dom, purity, gpath))
    Xcl = Xcl.reshape(shape + (3,))
    exists = Ecl > 0

    # 4) 오검출: 한 칸을 더 붙인다(공칭 빔 방향 위의 임의 거리).
    fa = rng.random(N) < model.false_alarm_rate
    fa_path = np.full(N, np.nan)
    fa_path[fa] = rng.uniform(lidar.min_range, model.false_alarm_max_range, fa.sum())
    o, d = ft.center.origins.reshape(-1, 3), ft.center.dirs.reshape(-1, 3)
    Ecl = np.vstack([Ecl, np.where(fa, thr + np.abs(rng.normal(0.0, sig_S, N)), 0.0)])
    Pcl = np.vstack([Pcl, fa_path])
    dom = np.vstack([dom, np.where(fa, ReturnType.FALSE_ALARM, ReturnType.NONE)])
    purity = np.vstack([purity, np.ones(N)])
    gpath = np.vstack([gpath, fa_path])
    Xcl = np.concatenate([Xcl, (o + np.nan_to_num(fa_path)[:, None] * d)[None]], axis=0)
    exists = np.vstack([exists, fa])
    forced = np.zeros_like(exists)  # 오검출 칸만 문턱값과 무관하게 검출로 확정
    forced[-1] = fa

    # 5) 검출, 거리 잡음, 양자화(L2와 같은 방식)
    S_meas = np.where(forced, Ecl, Ecl + rng.normal(0.0, sig_S, Ecl.shape))
    det = exists & (forced | (S_meas > thr))
    reported_true = np.nan_to_num(Pcl) + lidar.range_offset
    meas = Pcl.copy()
    if model.range_noise:
        meas = meas + rng.normal(0.0, 1.0, meas.shape) * lidar.range_precision(reported_true)
    reported = meas + lidar.range_offset
    if model.quantization > 0:
        reported = np.round(reported / model.quantization) * model.quantization
    det &= np.nan_to_num(reported) >= lidar.min_range

    # 6) 가장 강한 봉우리 2개를 강한 순서로 남긴다(Ouster 기본 귀환 순서).
    keyS = np.where(det, S_meas, -np.inf)
    top = np.argsort(-keyS, axis=0)[:2]  # (2, N)
    take = lambda a: np.take_along_axis(a, top, 0)  # noqa: E731
    sd = take(det)
    rng_mm = np.where(sd, np.round(np.nan_to_num(take(reported)) * 1000.0), 0).astype(np.int64)
    sig = np.where(sd, take(S_meas) / thr, 0.0)
    refl = np.where(sd, take(S_meas) * np.nan_to_num(take(reported)) ** 2, 0.0)  # 겉보기 반사율 S·r²
    gtt = np.where(sd, take(dom), ReturnType.NONE)
    gtp = np.where(sd[..., None], np.take_along_axis(Xcl, top[..., None], 0), np.nan)
    gpa = np.where(sd, take(gpath), np.nan)
    pur = np.where(sd, take(purity), np.nan)
    # (2, N, ...) -> (2, H, W, ...)
    g = lambda a: a.reshape((2, H, W) + a.shape[2:])  # noqa: E731
    return FootprintFrame(origins=ft.center.origins, dirs=ft.center.dirs, range_offset=ft.center.range_offset,
                          range_mm=g(rng_mm), signal=g(sig), reflectivity=g(refl), gt_type=g(gtt),
                          gt_point=g(gtp), gt_path=g(gpa), purity=g(pur))


__all__ = ["BeamFootprint", "FootprintTrace", "FootprintFrame", "trace_footprint", "compose_footprint"]
