"""4단계 — 반사 보정: 확인된 거울에 대해 모든 귀환을 분류하고 반사 오류점을 복원한다
(설계서 §4.5–4.7, §6.11–6.13)."""

from .householder import Recovery, RecoveryResult, recover_observations, recover_sphere
from .mirror_model import PointClass, SphereModel, classify_by_range, ray_sphere_front
from .plane_baseline import fit_plane, recover_observations_plane, recover_plane

__all__ = [
    "PointClass", "SphereModel", "classify_by_range", "ray_sphere_front",
    "Recovery", "RecoveryResult", "recover_observations", "recover_sphere",
    "fit_plane", "recover_observations_plane", "recover_plane",
]
