"""3D 뷰어 장면에 쓰는 곰돌이 인형 대상물이다(뷰어 장면, 그리고 Shadow Boxing 배치 장면 :func:`~cmlr.scene.presets.sb_scene`에 쓴다).

인형은 타원체(몸통, 머리, 귀, 주둥이, 코, 눈, 팔, 다리, 발바닥)의 합집합이므로 광선 추적에서
교점과 법선을 정확히 구할 수 있다. 각 부위는 고유한 근적외선 반사율을 가진다(865 nm에서의 가정값):

    털 (갈색 폴리에스터 봉제)        0.45   직물 염료는 근적외선에서 대체로 밝다
    주둥이, 배, 발바닥 (크림색)      0.60
    눈, 코 (검은 플라스틱)           0.05

부위 코드는 ``PART_BASE + 역할 번호``이다. 이 값은 ``MirrorPart.FRONT``도 아니고 투과 부위도 아니므로
추적기는 모든 부위를 확산 반사면으로 다룬다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import normalize, rotation_z
from .primitives import INF, Material, _face_ray

# 부위 코드의 시작값: MirrorPart 코드(0–5)와 겹치지 않게 10부터 쓴다
PART_BASE = 10
ROLES = ("fur", "cream", "dark")
ROLE_REFLECTIVITY = {"fur": 0.45, "cream": 0.60, "dark": 0.05}


def _rot_x(a: float) -> np.ndarray:
    """X축 둘레 회전행렬(각 ``a``[rad])이다."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(a: float) -> np.ndarray:
    """Y축 둘레 회전행렬(각 ``a``[rad])이다."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@dataclass
class Ellipsoid:
    """타원체: 중심 ``center``, 반축 길이 ``radii``[m]이며 반축 방향은 ``rotation``의 열(월드 좌표계)이다."""

    center: np.ndarray
    radii: np.ndarray
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    name: str = "ellipsoid"
    role: str = "fur"

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, float)
        self.radii = np.asarray(self.radii, float)
        self.rotation = np.asarray(self.rotation, float)

    def intersect(self, o, d, eps=1e-9):
        """N개 광선의 가장 가까운 교점 거리 t > eps (없으면 ``inf``)와 광선 쪽을 향한 단위 법선을 반환한다.

        타원체를 단위 구로 보내는 아핀 변환 공간에서 2차 방정식을 푼다.
        """
        # 국소 좌표로 옮긴 뒤 반축 길이로 나누면 타원체가 단위 구가 된다
        lo = ((o - self.center) @ self.rotation) / self.radii
        ld = (d @ self.rotation) / self.radii  # 아핀 변환에서 매개변수 t는 그대로 유지된다
        # |lo + t ld|^2 = 1 의 근: a t^2 + 2 b t + c = 0
        a = np.sum(ld * ld, axis=1)
        b = np.sum(ld * lo, axis=1)
        c = np.sum(lo * lo, axis=1) - 1.0
        disc = b * b - a * c
        sq = np.sqrt(np.where(disc >= 0.0, disc, np.nan))
        t0, t1 = (-b - sq) / a, (-b + sq) / a
        # 앞쪽 근이 eps보다 크면 그것을, 아니면(원점이 내부) 뒤쪽 근을 쓴다
        t = np.where(t0 > eps, t0, np.where(t1 > eps, t1, np.nan))
        t = np.where(np.isnan(t), INF, t)
        p = lo + np.where(np.isfinite(t), t, 0.0)[:, None] * ld
        n = normalize((p / self.radii) @ self.rotation.T)  # 월드 축에서 본 |x/r|^2 의 기울기
        return t, _face_ray(n, d)


@dataclass
class TeddyBear:
    """바닥에 앉아 ``facing``(수평 방향)을 바라보는 곰돌이 인형이다.

    ``base``는 몸통 중심 아래의 바닥 점이고, ``height``는 인형 크기를 정한다
    (앉은 상태에서 귀 꼭대기까지의 높이[m]; 기본 0.85 m로 큰 봉제 인형 크기).
    """

    base: np.ndarray
    facing: np.ndarray
    height: float = 0.85
    name: str = "teddy_bear"
    material: Material = field(default_factory=lambda: Material(ROLE_REFLECTIVITY["fur"]))
    parts: list = field(init=False)

    def __post_init__(self) -> None:
        self.base = np.asarray(self.base, float)
        # 바라보는 방향의 수평 성분만 써서 Z축 둘레 회전(yaw)을 구한다
        f = np.asarray(self.facing, float).copy()
        f[2] = 0.0
        yaw = np.arctan2(f[1], f[0])
        Q = rotation_z(yaw)  # 국소 좌표: x = 바라보는 방향, y = 왼쪽, z = 위쪽
        s = self.height / 0.85  # 아래 부위 치수는 높이 0.85 m 기준 값이다
        parts = []

        def add(name, c, r, role="fur", R=np.eye(3)):
            # c: 국소 좌표의 중심[m], r: 반축 길이[m], R: 국소 좌표에서의 추가 회전
            parts.append(Ellipsoid(self.base + s * (Q @ np.asarray(c, float)), s * np.asarray(r, float),
                                   Q @ R, name=name, role=role))

        add("body", [0.00, 0.00, 0.30], [0.20, 0.23, 0.28])
        add("belly", [0.075, 0.00, 0.27], [0.14, 0.16, 0.19], "cream")
        add("head", [0.02, 0.00, 0.66], [0.16, 0.175, 0.155])
        # 좌우 대칭 부위 (side = +1: 왼쪽, -1: 오른쪽)
        for side in (1.0, -1.0):
            add("ear", [-0.01, side * 0.125, 0.79], [0.035, 0.06, 0.06], "fur")
            add("ear_inner", [0.012, side * 0.125, 0.785], [0.018, 0.04, 0.04], "cream")
            add("eye", [0.15, side * 0.06, 0.705], [0.022, 0.022, 0.022], "dark")
            # 팔은 X축 둘레로 28°(좌우 대칭), Y축 둘레로 -25° 기울여 몸통에서 벌어지게 한다
            add("arm", [0.05, side * 0.215, 0.37], [0.065, 0.065, 0.16], "fur",
                _rot_x(side * np.radians(28.0)) @ _rot_y(np.radians(-25.0)))
            add("leg", [0.19, side * 0.12, 0.09], [0.17, 0.085, 0.085])
            add("foot_pad", [0.355, side * 0.12, 0.09], [0.022, 0.065, 0.068], "cream")
        add("muzzle", [0.145, 0.00, 0.625], [0.075, 0.085, 0.062], "cream")
        add("nose", [0.215, 0.00, 0.645], [0.022, 0.034, 0.022], "dark")
        self.parts = parts
        # 모든 부위를 감싸는 경계 구(중심, 반경): 각 타원체를 가장 긴 반축의 구로 보고 상자를 잡은 뒤
        # 그 상자의 외접구를 쓴다
        lo = np.min([p.center - p.radii.max() for p in parts], axis=0)
        hi = np.max([p.center + p.radii.max() for p in parts], axis=0)
        self._bound_c, self._bound_r = (lo + hi) / 2.0, float(np.linalg.norm(hi - lo) / 2.0)

    def reflectivity_for(self, part: np.ndarray) -> np.ndarray:
        """부위 코드 배열 ``part``에 대응하는 확산 반사율 배열을 반환한다."""
        refl = np.array([ROLE_REFLECTIVITY[r] for r in ROLES])
        return refl[np.clip(np.asarray(part) - PART_BASE, 0, len(ROLES) - 1)]

    def intersect(self, o, d, eps=1e-9):
        """N개 광선과 인형의 가장 가까운 교점을 구한다.

        반환:
            (t, normal, part): 교점 거리 (N,) [m] (없으면 ``inf``), 광선 쪽 단위 법선 (N, 3),
            부위 코드 (N,).
        """
        N = len(o)
        t_best = np.full(N, INF)
        n_best = np.zeros((N, 3))
        part = np.full(N, PART_BASE, int)
        oc = o - self._bound_c  # 먼저 경계 구로 거른다: 대부분의 빔은 인형 근처에 오지 않는다
        b = np.sum(d * oc, axis=1)
        # 경계 구와 만나고(판별식 ≥ 0) 구가 광선 뒤쪽에 완전히 있지 않은 빔만 남긴다
        near = (b * b - (np.sum(oc * oc, axis=1) - self._bound_r ** 2) >= 0.0) & (b < self._bound_r)
        idx = np.flatnonzero(near)
        if idx.size == 0:
            return t_best, n_best, part
        # 남은 빔에 대해 부위별 교점 중 가장 가까운 것을 고른다
        for p in self.parts:
            t, n = p.intersect(o[idx], d[idx], eps)
            closer = t < t_best[idx]
            sel = idx[closer]
            t_best[sel] = t[closer]
            n_best[sel] = n[closer]
            part[sel] = PART_BASE + ROLES.index(p.role)
        return t_best, n_best, part

    def describe(self) -> list[dict]:
        """뷰어에 넘길 기하 정보이며 타원체 하나당 항목 하나이다."""
        return [{"name": p.name, "role": p.role, "center": p.center.tolist(), "radii": p.radii.tolist(),
                 "rot": p.rotation.T.reshape(-1).tolist(), "reflectivity": ROLE_REFLECTIVITY[p.role]}
                for p in self.parts]


def teddy_scene(radius=1.0, mirror_distance=4.0, half_width=0.425, mirror_height=0.3, yaw_deg=25.0,
                pitch_deg=-5.0, frame_width=0.03, bear_base=(3.4, -1.1), bear_height=1.3):
    """뷰어용 장면을 만든다.

    E3 평가 기하(:func:`e1_scene` 기본값)의 방과 볼록거울을 그대로 쓰고, 대상 물체 세 개를
    큰 곰돌이 인형 하나(앉은 높이 1.3 m)로 바꾼다. 인형은 거울 옆 약 1 m 지점, 반사된 빔 부채꼴이
    닿는 곳에 앉아 거울을 바라본다.

    반환:
        (scene, mirror, bear)
    """
    from .presets import room
    from .primitives import Scene, SphereMirror

    scene = Scene()
    room(scene)
    # 거울 배치는 e1_scene과 같다
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    facing = normalize([-np.cos(pitch) * np.cos(yaw), -np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    mirror = scene.add(SphereMirror.from_apex([mirror_distance, 0.0, mirror_height], facing, radius, half_width,
                                              frame_width=frame_width, name="mirror"))
    base = np.array([bear_base[0], bear_base[1], -1.0])  # 바닥 높이 z = -1 m
    bear = scene.add(TeddyBear(base, mirror.apex - base, height=bear_height))
    return scene, mirror, bear


__all__ = ["Ellipsoid", "TeddyBear", "ROLE_REFLECTIVITY", "PART_BASE", "teddy_scene"]
