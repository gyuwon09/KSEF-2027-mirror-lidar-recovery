"""장면 모델 패키지: 광선 추적에 쓰는 기본 도형(평면·상자·공·구면 볼록거울 등)과 장면 컨테이너이다.

실험용 장면 구성은 :mod:`cmlr.scene.presets`, 뷰어용 곰돌이 인형 장면은
:mod:`cmlr.scene.teddy` 에 있다(설계서 §7.3).
"""

from .primitives import (
    Ball,
    Box,
    Foliage,
    GlassPane,
    GlassSphereCap,
    InfinitePlane,
    Material,
    MirrorPart,
    PlaneMirror,
    Rectangle,
    Scene,
    SphereMirror,
)

__all__ = [
    "Ball",
    "Box",
    "Foliage",
    "GlassPane",
    "GlassSphereCap",
    "InfinitePlane",
    "Material",
    "MirrorPart",
    "PlaneMirror",
    "Rectangle",
    "Scene",
    "SphereMirror",
]
