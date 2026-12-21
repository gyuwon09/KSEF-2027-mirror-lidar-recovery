"""2단계 — 구면 추정과 그 정보 충분성 평가(설계서 §6.3–6.5, §6.7).

clustering.py          거울 표면 후보점에 대한 DBSCAN 군집화(§6.3)
sphere_ransac.py       최소 4점 구면으로 이상점을 제거하는 RANSAC(§6.4)
sphere_fit.py          선형, 직교거리, 빔 거리 잔차 구면 피팅(§4.4, §6.7)
sphere_estimation.py   Dual Return 관측에서 구면을 추정하는 전체 흐름(§6.2–6.4, §6.7)
sufficiency.py         추정 결과의 정보 충분성 지표와 채택 규칙(§6.5)
edge_filter.py         빔 발자국이 후보 영역 경계를 넘을 수 있는 테두리 빔을 빼는 필터(E5 §6)
"""

from .sphere_estimation import ESTIMATORS, PipelineParams, SphereEstimate, estimate_sphere
from .sphere_fit import SphereFit, fit_sphere_geometric, fit_sphere_linear, fit_sphere_ray
from .sufficiency import SufficiencyReport, SufficiencyThresholds, assess

__all__ = [
    "ESTIMATORS", "PipelineParams", "SphereEstimate", "estimate_sphere",
    "SphereFit", "fit_sphere_geometric", "fit_sphere_linear", "fit_sphere_ray",
    "SufficiencyReport", "SufficiencyThresholds", "assess",
]
