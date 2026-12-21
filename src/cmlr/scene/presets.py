"""실험에서 반복해 쓰는 장면 구성이다(설계서 §7.3, §8).

좌표계: 센서는 월드 원점에 있고 X축은 거울 쪽(앞), Z축은 위쪽이며 길이 단위는 m이다.
바닥은 z = -1 m이므로 센서는 바닥에서 1 m 높이에 있다.
"""

from __future__ import annotations

import numpy as np

from ..geometry import normalize
from .primitives import Ball, Box, Foliage, GlassPane, GlassSphereCap, InfinitePlane, Material, Scene, SphereMirror


def room(scene: Scene, x=(-6.0, 9.0), y=(-6.0, 6.0), floor_z=-1.0, ceiling_z=2.5,
         reflectivity=0.4) -> Scene:
    """닫힌 상자 모양의 방을 ``scene``에 추가한다.

    거울에서 반사된 빔이 (거의) 모두 어딘가에 닿도록 바닥·천장·벽 네 면을 무한 평면으로 둔다.
    ``x``, ``y``는 벽의 위치 범위[m], ``reflectivity``는 모든 면의 확산 반사율이다.
    """
    m = Material(reflectivity)
    # 각 면의 법선은 방 안쪽을 향한다
    scene.add(InfinitePlane([0, 0, floor_z], [0, 0, 1], m, name="floor"))
    scene.add(InfinitePlane([0, 0, ceiling_z], [0, 0, -1], m, name="ceiling"))
    scene.add(InfinitePlane([x[0], 0, 0], [1, 0, 0], m, name="wall_x0"))
    scene.add(InfinitePlane([x[1], 0, 0], [-1, 0, 0], m, name="wall_x1"))
    scene.add(InfinitePlane([0, y[0], 0], [0, 1, 0], m, name="wall_y0"))
    scene.add(InfinitePlane([0, y[1], 0], [0, -1, 0], m, name="wall_y1"))
    return scene


def e1_scene(mirror_distance=4.0, radius=1.0, half_width=0.425, mirror_height=0.3,
             yaw_deg=25.0, pitch_deg=-5.0, frame_width=0.03) -> tuple[Scene, SphereMirror]:
    """구면을 아는 조건의 장면이다(실험 E1).

    센서는 월드 원점, 바닥에서 1 m 높이에 있다. 구면 볼록거울(기본 R = 1 m, 너비 0.85 m —
    설계서 §5.2의 기준 조건)을 +X 방향으로 ``mirror_distance``만큼 앞에 둔다. 거울 꼭짓점의
    법선은 센서 쪽을 향한 상태에서 Z축 둘레로 ``yaw_deg``만큼 돌리고 ``pitch_deg``만큼 기울여,
    반사된 빔이 대상 물체가 서 있는 방의 옆쪽을 훑도록 한다.

    반환:
        (scene, mirror)
    """
    scene = Scene()
    room(scene)
    # 거울 꼭짓점의 바깥 법선: 센서 방향(-X)에서 yaw만큼 돌리고 pitch만큼 기울인 단위벡터
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    facing = normalize([-np.cos(pitch) * np.cos(yaw), -np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    mirror = scene.add(SphereMirror.from_apex([mirror_distance, 0.0, mirror_height], facing,
                                              radius, half_width, frame_width=frame_width, name="mirror"))
    # 대상 물체(확산 반사): 거울이 바라보는 쪽, 센서가 직접 보는 시야 밖에 둔다
    # (사람 크기 상자 1.7 m 높이, 공, 나무 상자; Box 크기 인자는 반폭[m], Ball은 반경[m])
    scene.add(Box([2.2, -3.2, -0.15], [0.25, 0.25, 0.85], material=Material(0.5), name="person_box"))
    scene.add(Ball([3.6, -3.8, -0.55], 0.45, material=Material(0.6), name="ball"))
    scene.add(Box([0.8, -4.2, -0.6], [0.6, 0.4, 0.4], material=Material(0.5), name="crate"))
    return scene, mirror


# 실험 E4의 대조 물체 종류 (첫 항목이 양성 대조인 거울, 나머지는 음성 대조)
CONTROL_KINDS = ("mirror", "none", "ball", "foliage", "glass_pane", "glass_cap")


def e4_scene(kind: str, mirror_distance=4.0, radius=1.0, half_width=0.425, mirror_height=0.3,
             yaw_deg=25.0, pitch_deg=-5.0, frame_width=0.03, seed=0):
    """E1의 방에서 거울을 같은 자리의 대조 물체로 바꾼 장면이다(실험 E4).

    mirror      :func:`e1_scene` 의 구면 볼록거울(양성 대조)
    none        아무것도 두지 않는다
    ball        불투명한 확산 반사 공(반경 0.45 m, 공의 앞 끝이 거울 꼭짓점 위치)
    foliage     빔을 일부만 가리는 잎사귀 덤불(꼭짓점에서 0.4 m 뒤를 중심으로 하는 1 m 정육면체)
    glass_pane  꼭짓점을 지나고 거울과 같은 방향을 향하는 평평한 투명 유리판(0.85 m 정사각형)
    glass_cap   거울과 기하·테두리 프레임이 완전히 같은 투명 볼록 캡(어려운 음성 대조)

    반환:
        (scene, 대조 물체 또는 None)
    """
    if kind == "mirror":
        return e1_scene(mirror_distance, radius, half_width, mirror_height, yaw_deg, pitch_deg, frame_width)
    scene = Scene()
    room(scene)
    # 거울 꼭짓점의 위치와 바깥 법선은 e1_scene과 같게 잡는다
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    facing = normalize([-np.cos(pitch) * np.cos(yaw), -np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    apex = np.array([mirror_distance, 0.0, mirror_height])
    obj = None
    if kind == "ball":
        # 중심을 반경만큼 뒤로 두어 공의 앞 끝이 꼭짓점과 일치
        obj = scene.add(Ball(apex - 0.45 * facing, 0.45, material=Material(0.3), name="control_ball"))
    elif kind == "foliage":
        obj = scene.add(Foliage(apex - 0.4 * facing, np.array([0.5, 0.5, 0.5]), seed=seed, name="foliage"))
    elif kind == "glass_pane":
        # 유리판의 면내 축 u(수평), v를 facing에 수직하게 잡는다
        u = normalize(np.cross([0.0, 0.0, 1.0], facing))
        v = np.cross(facing, u)
        obj = scene.add(GlassPane(apex, u, v, half_width, half_width, name="glass_pane"))
    elif kind == "glass_cap":
        obj = scene.add(GlassSphereCap.from_apex(apex, facing, radius, half_width, frame_width=frame_width,
                                                 name="glass_cap"))
    elif kind != "none":
        raise ValueError(f"unknown control kind {kind!r}")
    # 대상 물체는 e1_scene과 같은 위치에 둔다
    scene.add(Box([2.2, -3.2, -0.15], [0.25, 0.25, 0.85], material=Material(0.5), name="person_box"))
    scene.add(Ball([3.6, -3.8, -0.55], 0.45, material=Material(0.6), name="ball"))
    scene.add(Box([0.8, -4.2, -0.6], [0.6, 0.4, 0.4], material=Material(0.5), name="crate"))
    return scene, obj



# Shadow Boxing(Kim & Paek, ICTC 2025) 실험 배치를 본뜬 장면의 기하 [m, °].
# 논문에는 거리·크기 수치가 없어 그림 6 사진에서 어림한 **가정값**이다. 거울 규격(지름 0.85 m,
# 테두리 3 cm, 반경 R)과 대상 물체(곰 인형)는 기존 장면과 같게 두고, 배치만 Shadow Boxing처럼 바꾼다:
#   - 거울을 센서 가까이 둔다. 지름 0.85 m 거울 전체가 수직 시야(±22.5°) 안에 들어오는 가장 가까운
#     거리가 약 1.03 m(0.425 m / tan 22.5°)이므로 1.1 m로 둔다.
#   - 거울은 세로로 서 있고(pitch 0°) 중심이 센서 높이에 있다.
#   - 반사된 빔은 센서 옆쪽으로 가고, 대상 물체는 센서 옆에 있다.
#   - 방은 실내 연구실 크기(6 m × 6 m, 천장 2.7 m)이다.
SB_GEOMETRY = dict(mirror_distance=1.1, half_width=0.425, mirror_height=0.0, yaw_deg=20.0, pitch_deg=0.0,
                   frame_width=0.03)


def sb_scene(radius=1.0, mirror_distance=1.1, half_width=0.425, mirror_height=0.0, yaw_deg=20.0, pitch_deg=0.0,
             frame_width=0.03, bear_base=(-0.45, -1.3), bear_height=1.3) -> tuple[Scene, SphereMirror]:
    """Shadow Boxing 실험 배치를 본뜬 실내 연구실 장면이다(가정값은 ``SB_GEOMETRY`` 참고).

    거울 규격과 곰 인형(앉은 높이 1.3 m, :class:`~cmlr.scene.teddy.TeddyBear`)은 뷰어 장면
    (:func:`~cmlr.scene.teddy.teddy_scene`)과 같다. 거울 꼭짓점 법선을 ``yaw_deg``만큼 돌려, 반사된 빔
    부채꼴이 센서 옆 뒤쪽에 앉은 인형을 훑게 한다. 인형은 거울에서 약 2 m, 다중 시점(±30°)의 센서
    위치에서도 0.9 m 이상 떨어져 있다.

    반환:
        (scene, mirror)
    """
    from .teddy import TeddyBear

    scene = Scene()
    room(scene, x=(-2.5, 3.5), y=(-3.0, 3.0), floor_z=-1.0, ceiling_z=1.7)
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    facing = normalize([-np.cos(pitch) * np.cos(yaw), -np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    mirror = scene.add(SphereMirror.from_apex([mirror_distance, 0.0, mirror_height], facing,
                                              radius, half_width, frame_width=frame_width, name="mirror"))
    base = np.array([bear_base[0], bear_base[1], -1.0])  # 바닥 높이 z = -1 m
    scene.add(TeddyBear(base, mirror.apex - base, height=bear_height))
    return scene, mirror
