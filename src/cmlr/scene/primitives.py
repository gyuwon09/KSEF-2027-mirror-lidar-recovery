"""광선 추적용 장면 기본 도형이다(설계서 §7.3).

모든 도형은 N개 광선(``o``, ``d``의 형상 (N, 3), ``d``는 단위 길이)에 대해
``intersect(o, d, eps)``를 제공하며 다음을 반환한다.

* ``t``      (N,)   광선을 따라 처음 만나는 교점까지의 거리, 없으면 ``inf``;
* ``normal`` (N, 3) 들어오는 광선 쪽을 향한 단위 표면 법선;
* ``part``   (N,)   세부 표면을 나타내는 정수 코드(:class:`MirrorPart` 참고).

거울은 불투명하다(가정 A1): 앞면만 정반사하고, 껍질의 뒷면과 테두리 프레임은 확산 반사한다.

투과 표면(실험 E4, 마일스톤 M5의 음성 대조): 유리(``GLASS``)와 빔을 일부만 가리는
잎사귀(``LEAF``)는 약한 귀환을 보내고 빔을 그대로 직진시키며, 왕복 세기 계수는 ``transmission**2`` 이다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from ..geometry import normalize

INF = np.inf


class MirrorPart(IntEnum):
    """세부 표면 코드이다. 확산 반사 도형은 항상 ``DIFFUSE``를 보고한다."""

    DIFFUSE = 0
    FRONT = 1  # 정반사하는 거울 앞면
    BACK = 2  # 거울 껍질의 뒷면 (확산 반사)
    FRAME = 3  # 테두리 프레임 (확산 반사)
    GLASS = 4  # 투과하는 유리 표면 (약한 표면 귀환, 빔은 계속 진행)
    LEAF = 5  # 빔을 일부만 가리는 잎사귀 (약한 확산 반사 귀환, 빔은 계속 진행)


# 빔이 맞은 뒤에도 계속 진행하는(투과) 세부 표면
TRANSMISSIVE_PARTS = (MirrorPart.GLASS, MirrorPart.LEAF)


@dataclass(frozen=True)
class Material:
    """램버트 확산 반사율([0, 1])이다. 복사 측정(radiometry)은 마일스톤 M2에서 더해진다."""

    reflectivity: float = 0.5


def _face_ray(normal: np.ndarray, d: np.ndarray) -> np.ndarray:
    """법선이 들어오는 광선 쪽을 향하도록(n·d < 0) 필요한 경우 부호를 뒤집는다."""
    sign = np.where(np.sum(normal * d, axis=-1, keepdims=True) > 0.0, -1.0, 1.0)
    return normal * sign


def _sphere_roots(o: np.ndarray, d: np.ndarray, center: np.ndarray, radius: float):
    """단위 방향 d에 대해 |o + t d - C|^2 = R^2 의 두 근을 반환한다(실근이 없으면 NaN).

    b = d·(o - C), c = |o - C|^2 - R^2 로 두면 t = -b ∓ sqrt(b^2 - c) 이며,
    이는 B = 2b, K = c 로 둔 설계서 §4.5의 식과 같다. 반환 순서는 (가까운 근, 먼 근)이다.
    """
    oc = o - center
    b = np.sum(d * oc, axis=-1)
    c = np.sum(oc * oc, axis=-1) - radius * radius
    disc = b * b - c
    # 판별식이 음수인 광선(구와 만나지 않음)은 NaN으로 표시
    sq = np.sqrt(np.where(disc >= 0.0, disc, np.nan))
    return -b - sq, -b + sq


def _plane_t(o: np.ndarray, d: np.ndarray, point: np.ndarray, normal: np.ndarray, eps: float):
    """점 ``point``와 법선 ``normal``로 정한 평면과 광선의 교점 거리 t (N,)를 구한다.

    광선이 평면과 거의 평행하거나 교점이 ``eps`` 이하(뒤쪽)이면 ``inf``이다.
    """
    denom = d @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((point - o) @ normal) / denom
    return np.where((np.abs(denom) > 1e-12) & (t > eps), t, INF)


# ---------------------------------------------------------------------------
# 확산 반사 도형
# ---------------------------------------------------------------------------
@dataclass
class InfinitePlane:
    """무한 평면이다(방의 바닥·천장·벽에 쓴다). ``normal``은 생성 시 정규화된다."""

    point: np.ndarray
    normal: np.ndarray
    material: Material = field(default_factory=Material)
    name: str = "plane"

    def __post_init__(self) -> None:
        self.point = np.asarray(self.point, float)
        self.normal = normalize(self.normal)

    def intersect(self, o, d, eps=1e-9):
        """N개 광선과 평면의 교점 (t, normal, part)를 반환한다(모듈 설명 참고)."""
        t = _plane_t(o, d, self.point, self.normal, eps)
        n = _face_ray(np.broadcast_to(self.normal, o.shape).copy(), d)
        return t, n, np.zeros(len(o), int)


@dataclass
class Rectangle:
    """유한한 평면 직사각형이다: 중심, 면 안의 두 단위 축, 축별 반폭[m]으로 정한다."""

    center: np.ndarray
    axis_u: np.ndarray
    axis_v: np.ndarray
    half_u: float
    half_v: float
    material: Material = field(default_factory=Material)
    name: str = "rectangle"

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, float)
        self.axis_u = normalize(self.axis_u)
        self.axis_v = normalize(self.axis_v)
        self.normal = normalize(np.cross(self.axis_u, self.axis_v))

    def intersect(self, o, d, eps=1e-9):
        """N개 광선과 직사각형의 교점 (t, normal, part)를 반환한다."""
        # 1) 직사각형을 포함하는 평면과의 교점
        t = _plane_t(o, d, self.center, self.normal, eps)
        # 2) 교점을 중심 기준 좌표로 옮겨 두 축 방향 반폭 안에 드는지 확인
        p = o + np.where(np.isfinite(t), t, 0.0)[:, None] * d - self.center
        inside = (np.abs(p @ self.axis_u) <= self.half_u) & (np.abs(p @ self.axis_v) <= self.half_v)
        t = np.where(inside, t, INF)
        n = _face_ray(np.broadcast_to(self.normal, o.shape).copy(), d)
        return t, n, np.zeros(len(o), int)


@dataclass
class Box:
    """방향을 가진 상자이다: 중심, 회전행렬(열 = 월드 좌표계에서의 상자 축), 축별 반폭[m]으로 정한다."""

    center: np.ndarray
    half_size: np.ndarray
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    material: Material = field(default_factory=Material)
    name: str = "box"

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, float)
        self.half_size = np.asarray(self.half_size, float)
        self.rotation = np.asarray(self.rotation, float)

    def intersect(self, o, d, eps=1e-9):
        """N개 광선과 상자의 교점 (t, normal, part)를 슬랩(slab) 방법으로 구한다.

        광선 원점이 상자 안에 있으면 빠져나가는 면의 교점을 반환한다.
        """
        # 1) 상자 국소 좌표로 변환 (축 정렬 상자 문제로 바꿈)
        lo = (o - self.center) @ self.rotation
        ld = d @ self.rotation
        # 2) 축마다 두 슬랩 평면 ±half_size 와의 교점 거리
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / ld
            t_a = (-self.half_size - lo) * inv
            t_b = (self.half_size - lo) * inv
        # 축에 평행한 광선이 슬랩 경계 위에 있어 0·inf = NaN 이 된 경우를 무한 구간으로 처리
        t_a = np.where(np.isnan(t_a), -INF, t_a)
        t_b = np.where(np.isnan(t_b), INF, t_b)
        # 3) 세 슬랩 구간의 공통 부분 [t_min, t_max]
        t_near_axis = np.minimum(t_a, t_b)
        t_far_axis = np.maximum(t_a, t_b)
        t_min = t_near_axis.max(axis=1)
        t_max = t_far_axis.min(axis=1)
        hit = (t_max >= t_min) & (t_max > eps)
        # 원점이 상자 밖이면 들어가는 교점 t_min, 안이면 나가는 교점 t_max
        t = np.where(t_min > eps, t_min, t_max)
        t = np.where(hit, t, INF)
        # 4) 법선: 들어가는(또는 나가는) 경계를 만든 축
        axis = np.where(t_min > eps, t_near_axis.argmax(axis=1), t_far_axis.argmin(axis=1))
        local_n = np.zeros_like(lo)
        local_n[np.arange(len(o)), axis] = 1.0
        n = _face_ray(local_n @ self.rotation.T, d)
        return t, n, np.zeros(len(o), int)


@dataclass
class Ball:
    """불투명한 확산 반사 구이다(음성 대조로 쓴다: 거울이 아닌 구)."""

    center: np.ndarray
    radius: float
    material: Material = field(default_factory=Material)
    name: str = "ball"

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, float)

    def intersect(self, o, d, eps=1e-9):
        """N개 광선과 구의 교점 (t, normal, part)를 반환한다."""
        t0, t1 = _sphere_roots(o, d, self.center, self.radius)
        # 앞쪽 근을 우선 쓰고, 원점이 구 안에 있으면 뒤쪽 근을 쓴다
        t = np.where(t0 > eps, t0, np.where(t1 > eps, t1, np.nan))
        t = np.where(np.isnan(t), INF, t)
        p = o + np.where(np.isfinite(t), t, 0.0)[:, None] * d
        n = _face_ray((p - self.center) / self.radius, d)
        return t, n, np.zeros(len(o), int)


# ---------------------------------------------------------------------------
# 거울
# ---------------------------------------------------------------------------
@dataclass
class SphereMirror:
    """원형 테두리를 가진 구면 볼록거울 캡이다(가정 A1, 설계서 §6.9).

    매개변수
    --------
    center, radius : 구의 중심 C와 곡률반경 R [m].
    axis : C에서 거울 캡 중심을 향하는 단위벡터 v (바깥 방향).
    half_width : 물리적인 테두리 반경 w (거울 너비의 절반) [m]; α = arcsin(w/R).
    frame_width : 테두리 평면에서 잰 확산 반사 테두리 프레임의 반지름 방향 폭 [m].

    구 위의 점 M은 ((M - C)/R)·v >= cos α 일 때, 그리고 그때만 반사 영역(거울 캡)에 속한다
    (설계서 §6.9).
    """

    center: np.ndarray
    radius: float
    axis: np.ndarray
    half_width: float
    frame_width: float = 0.03
    back_material: Material = field(default_factory=lambda: Material(0.1))
    frame_material: Material = field(default_factory=lambda: Material(0.1))
    name: str = "sphere_mirror"
    front_part: int = MirrorPart.FRONT  # 투명 캡(GlassSphereCap)에서는 GLASS

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, float)
        self.axis = normalize(self.axis)
        if not 0.0 < self.half_width < self.radius:
            raise ValueError("half_width must satisfy 0 < w < R (cap smaller than a hemisphere)")
        # 캡의 반각 α: 구 중심에서 본 테두리까지의 각
        self.alpha = float(np.arcsin(self.half_width / self.radius))
        self.cos_alpha = float(np.cos(self.alpha))

    @classmethod
    def from_apex(cls, apex, facing, radius, half_width, **kw) -> "SphereMirror":
        """캡 꼭짓점의 위치와 꼭짓점에서의 바깥 법선 ``facing``으로 거울을 만든다(C = 꼭짓점 - R·facing)."""
        facing = normalize(facing)
        return cls(center=np.asarray(apex, float) - radius * facing, radius=radius, axis=facing,
                   half_width=half_width, **kw)

    @property
    def apex(self) -> np.ndarray:
        """캡의 꼭짓점 C + R v 이다."""
        return self.center + self.radius * self.axis

    @property
    def rim_center(self) -> np.ndarray:
        """테두리 평면의 중심 B = C + R cos α v 이다."""
        return self.center + self.radius * self.cos_alpha * self.axis

    @property
    def sagitta(self) -> float:
        """캡이 테두리 평면에서 튀어나온 높이 h = R - sqrt(R^2 - w^2) [m]이다."""
        return self.radius - np.sqrt(self.radius**2 - self.half_width**2)

    def in_cap(self, points: np.ndarray) -> np.ndarray:
        """구 위의 점 ``points`` (N, 3)가 거울 캡에 속하는지를 (N,) 불리언으로 반환한다."""
        # 경계에서의 부동소수점 오차를 1e-12 만큼 허용
        return ((points - self.center) / self.radius) @ self.axis >= self.cos_alpha - 1e-12

    def intersect(self, o, d, eps=1e-9):
        """N개 광선과 거울(앞면·껍질 뒷면·테두리 프레임)의 교점 (t, normal, part)를 반환한다.

        ``part``는 :class:`MirrorPart` 의 FRONT(또는 ``front_part``), BACK, FRAME 중 하나이고,
        어느 것과도 만나지 않으면 t = ``inf``, part = 0 이다.
        """
        N = len(o)
        # 1) 구 전체와의 두 교점과, 각 교점이 캡 안에 있는지
        t_near, t_far = _sphere_roots(o, d, self.center, self.radius)
        p_near = o + np.nan_to_num(t_near)[:, None] * d
        p_far = o + np.nan_to_num(t_far)[:, None] * d
        near_ok = (t_near > eps) & self.in_cap(p_near)
        far_ok = (t_far > eps) & self.in_cap(p_far)

        t = np.full(N, INF)
        part = np.zeros(N, int)
        normal = np.zeros((N, 3))
        # 2) 앞면: 구 밖에서 출발한 광선의 가까운 교점이 캡 위에 있는 경우
        outside = np.sum((o - self.center) ** 2, axis=1) > self.radius**2
        front = near_ok & outside
        t[front] = t_near[front]
        part[front] = self.front_part
        normal[front] = (p_near[front] - self.center) / self.radius
        # 3) 껍질 뒷면: 광선이 구 안쪽에서 캡에 도달하는 경우
        #    (원점이 구 안에 있거나, 캡 밖의 구면을 지나 들어온 뒤 먼 교점에서 캡에 닿는 경우)
        back_near = near_ok & ~outside
        back_far = ~front & ~back_near & far_ok
        t[back_near] = t_near[back_near]
        t[back_far] = t_far[back_far]
        part[back_near | back_far] = MirrorPart.BACK
        # 뒷면의 법선은 구 중심을 향한다(광선 쪽)
        normal[back_near] = -(p_near[back_near] - self.center) / self.radius
        normal[back_far] = -(p_far[back_far] - self.center) / self.radius
        # 4) 테두리 프레임: 테두리 평면에서 w <= rho <= w + frame_width 인 고리 영역
        #    (여기서 rho는 테두리 중심 B로부터의 반지름 거리)
        if self.frame_width > 0:
            B = self.rim_center
            tf = _plane_t(o, d, B, self.axis, eps)
            pf = o + np.where(np.isfinite(tf), tf, 0.0)[:, None] * d - B
            # 축 성분을 뺀 반지름 방향 거리
            radial = np.linalg.norm(pf - (pf @ self.axis)[:, None] * self.axis, axis=1)
            on_frame = np.isfinite(tf) & (radial >= self.half_width) & (radial <= self.half_width + self.frame_width)
            # 프레임이 지금까지의 교점보다 가까울 때만 덮어쓴다
            closer = on_frame & (tf < t)
            t[closer] = tf[closer]
            part[closer] = MirrorPart.FRAME
            normal[closer] = _face_ray(np.broadcast_to(self.axis, (int(closer.sum()), 3)).copy(), d[closer])
        return t, normal, part

    def material_for(self, part: np.ndarray) -> np.ndarray:
        """확산 반사 부위(프레임, 뒷면)의 반사율을 반환한다. 앞면은 정반사이므로 이 값을 쓰지 않는다."""
        return np.where(part == MirrorPart.FRAME, self.frame_material.reflectivity,
                        self.back_material.reflectivity)


@dataclass
class GlassSphereCap(SphereMirror):
    """거울과 같은 기하·테두리 프레임을 가진 투명 볼록 캡이다(어려운 음성 대조, E4).

    바깥 표면은 거울 표면처럼 귀환을 보내지만(모델 A/B) 빔은 그대로 직진해 통과하며,
    반사된 귀환(반사 오류점)은 생기지 않는다. 안쪽 표면은 따로 모델링하지 않는다(얇은 껍질).
    """

    transmission: float = 0.92  # 껍질의 편도 세기 투과율 (가정값)
    name: str = "glass_cap"
    front_part: int = MirrorPart.GLASS

    def intersect(self, o, d, eps=1e-9):
        """:meth:`SphereMirror.intersect` 와 같되, 캡 면은 안팎 모두 GLASS로 보고한다."""
        t, normal, part = super().intersect(o, d, eps)
        part = np.where(part == MirrorPart.BACK, MirrorPart.GLASS, part)  # 안쪽에서 보아도 여전히 유리
        t = np.where((part == MirrorPart.GLASS) & (np.sum((o - self.center) ** 2, axis=1) <= self.radius**2 + 1e-9),
                     INF, t)  # 이미 껍질 안에 들어온 빔은 두 번째 귀환 없이 빠져나간다
        return t, normal, part


@dataclass
class GlassPane(Rectangle):
    """평평한 투명 유리판이다(음성 대조, E4). 모든 교점을 GLASS로 보고한다."""

    transmission: float = 0.92  # 편도 세기 투과율 (가정값)
    name: str = "glass_pane"

    def intersect(self, o, d, eps=1e-9):
        """:meth:`Rectangle.intersect` 와 같되, part는 모두 GLASS이다."""
        t, n, _ = super().intersect(o, d, eps)
        return t, n, np.full(len(o), int(MirrorPart.GLASS))


@dataclass
class Foliage:
    """축 정렬 상자 안에 방향이 무작위인 작은 원판 잎사귀를 흩어 놓은 덤불이다(음성 대조, E4).

    빔 단면은 잎사귀에 일부만 가려진다(L2에서는 빔 폭이 없으므로 이를 계수로 근사한다).
    따라서 잎사귀는 ``coverage * reflectivity`` 만큼 귀환을 보내고, 빔은
    ``transmission = 1 - coverage`` 로 계속 진행한다.
    """

    center: np.ndarray
    half_size: np.ndarray
    n_leaves: int = 600
    leaf_radius: float = 0.04  # 잎사귀 원판 반경 [m]
    coverage: float = 0.5  # 잎사귀가 빔 단면을 가리는 비율
    material: Material = field(default_factory=lambda: Material(0.4))
    seed: int = 0
    name: str = "foliage"

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, float)
        self.half_size = np.asarray(self.half_size, float)
        # 잎사귀 위치는 상자 안 균일 분포, 법선 방향은 구면 위 균일 분포(정규분포 벡터의 정규화)
        g = np.random.default_rng(self.seed)
        self.leaf_pos = self.center + g.uniform(-1, 1, (self.n_leaves, 3)) * self.half_size
        self.leaf_n = normalize(g.normal(size=(self.n_leaves, 3)))
        self.transmission = 1.0 - self.coverage

    @property
    def leaf_reflectivity(self) -> float:
        """빔 단면의 일부만 가린 것을 반영한 잎사귀의 실효 반사율이다."""
        return self.coverage * self.material.reflectivity

    def intersect(self, o, d, eps=1e-9):
        """N개 광선과 가장 가까운 잎사귀 원판의 교점 (t, normal, part)를 반환한다."""
        N = len(o)
        t = np.full(N, INF)
        normal = np.zeros((N, 3))
        # 1) 잎사귀 반경만큼 넓힌 경계 상자와 만나는 광선만 후보로 고른다(슬랩 방법)
        lo, hi = self.center - self.half_size - self.leaf_radius, self.center + self.half_size + self.leaf_radius
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (lo - o) / d, (hi - o) / d
        tmin = np.nanmax(np.minimum(t0, t1), axis=1)
        tmax = np.nanmin(np.maximum(t0, t1), axis=1)
        cand = np.flatnonzero((tmax >= np.maximum(tmin, eps)))
        # 2) 후보 광선을 약 2048개씩 나누어 (광선 × 잎사귀) 배열의 메모리를 제한한다
        for blk in np.array_split(cand, max(1, len(cand) // 2048)):
            if blk.size == 0:
                continue
            oo, dd = o[blk], d[blk]
            # 3) 각 잎사귀 평면과의 교점 거리 tt (b, L)
            den = dd @ self.leaf_n.T  # (b, L)
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = np.einsum("lk,lk->l", self.leaf_pos, self.leaf_n)[None] - oo @ self.leaf_n.T
                tt = tt / den
            # 4) 교점이 잎사귀 중심에서 leaf_radius 이내이면 원판과 만난 것
            P = oo[:, None, :] + tt[..., None] * dd[:, None, :]
            hit = (np.abs(den) > 1e-9) & (tt > eps) & (np.linalg.norm(P - self.leaf_pos[None], axis=2) <= self.leaf_radius)
            tt = np.where(hit, tt, INF)
            # 5) 광선마다 가장 가까운 잎사귀를 고른다
            j = np.argmin(tt, axis=1)
            tb = tt[np.arange(len(blk)), j]
            t[blk] = tb
            normal[blk] = _face_ray(self.leaf_n[j], dd)
        part = np.where(np.isfinite(t), int(MirrorPart.LEAF), 0)
        return t, normal, part


@dataclass
class PlaneMirror:
    """직사각형 평면 거울이다(Shadow Boxing 설정; 검증과 비교 기준에 쓴다).

    ``axis_u × axis_v`` 방향이 반사하는 앞면이다. 테두리 프레임은 없다.
    """

    center: np.ndarray
    axis_u: np.ndarray
    axis_v: np.ndarray
    half_u: float
    half_v: float
    back_material: Material = field(default_factory=lambda: Material(0.1))
    name: str = "plane_mirror"

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, float)
        self.axis_u = normalize(self.axis_u)
        self.axis_v = normalize(self.axis_v)
        self.normal = normalize(np.cross(self.axis_u, self.axis_v))  # 반사하는 쪽

    def intersect(self, o, d, eps=1e-9):
        """N개 광선과 거울의 교점 (t, normal, part)를 반환한다. 앞면은 FRONT, 뒷면은 BACK이다."""
        t = _plane_t(o, d, self.center, self.normal, eps)
        p = o + np.where(np.isfinite(t), t, 0.0)[:, None] * d - self.center
        inside = (np.abs(p @ self.axis_u) <= self.half_u) & (np.abs(p @ self.axis_v) <= self.half_v)
        t = np.where(inside, t, INF)
        # 광선이 앞면 법선과 반대 방향으로 들어오면 앞면에 맞은 것
        front = (d @ self.normal) < 0.0
        part = np.where(front, MirrorPart.FRONT, MirrorPart.BACK).astype(int)
        n = np.where(front[:, None], self.normal, -self.normal)
        return t, n, part

    def material_for(self, part: np.ndarray) -> np.ndarray:
        """확산 반사 부위(뒷면)의 반사율을 반환한다."""
        return np.full(part.shape, self.back_material.reflectivity)


# ---------------------------------------------------------------------------
@dataclass
class Scene:
    """장면 물체의 목록이다. 물체 번호는 ``objects`` 안의 위치이다."""

    objects: list = field(default_factory=list)

    def add(self, obj):
        """물체를 추가하고 그 물체를 그대로 반환한다."""
        self.objects.append(obj)
        return obj

    def transmission(self, idx: np.ndarray) -> np.ndarray:
        """맞은 물체의 편도 세기 투과율이다(불투명 물체는 0). ``idx``는 물체 번호 배열이다."""
        out = np.zeros(np.shape(idx))
        for k, obj in enumerate(self.objects):
            # transmission 속성이 있는 물체(GlassSphereCap, GlassPane, Foliage)만 투과
            tr = getattr(obj, "transmission", None)
            if tr is not None:
                out[np.asarray(idx) == k] = tr
        return out

    def is_mirror(self, idx: int) -> bool:
        """``idx``번 물체가 거울(SphereMirror 또는 PlaneMirror, 하위 클래스 포함)이면 True이다."""
        return isinstance(self.objects[idx], (SphereMirror, PlaneMirror))

    def first_hit(self, o: np.ndarray, d: np.ndarray, eps: float = 1e-9):
        """모든 물체 중 가장 가까운 교점을 구한다.

        반환:
            (t, 물체 번호, part, normal). 형상은 (N,), (N,), (N,), (N, 3)이고,
            어떤 물체와도 만나지 않으면 물체 번호는 -1, t는 ``inf``이다.
        """
        N = len(o)
        t_best = np.full(N, INF)
        idx = np.full(N, -1)
        part = np.zeros(N, int)
        normal = np.zeros((N, 3))
        for k, obj in enumerate(self.objects):
            t, n, p = obj.intersect(o, d, eps)
            closer = t < t_best
            t_best[closer] = t[closer]
            idx[closer] = k
            part[closer] = p[closer]
            normal[closer] = n[closer]
        return t_best, idx, part, normal
