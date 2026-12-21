"""보정에 쓰는 거울 모델: 광선과 구면의 교점과 3분류.

설계서 §4.5(앞쪽 교점), §4.6(기울기 벡터로 구한 법선), §6.9(거울 캡 영역 검사),
§6.11(측정 거리에 의한 분류).

입력은 빔마다의 원점 ``S``, 단위 방향벡터 ``d``, 그리고 빔 원점에서 잰 경로 길이 ``rho``
(보고 거리에서 센서의 고정 오프셋 |n|을 뺀 값. 여기서 n은 Ouster 빔 원점 오프셋으로, 설계서
§4.1의 약 15.8 mm이며 법선 n과는 다르다)이다. 배열의 앞쪽 형태는 자유롭고, 벡터는 마지막 축에 둔다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from ..geometry import normalize


class PointClass(IntEnum):
    """설계서 §6.11의 3분류(와 해당 없음). t1은 센서–거울 거리, eps_r은 거리 허용 오차이다."""

    NOT_APPLICABLE = -1  # 빔이 확인된 반사 영역에 도달하지 않음(해당 없음)
    FRONT_NORMAL = 0  # rho < t1 - eps_r : 거울 앞의 정상점
    SURFACE = 1  # |rho - t1| <= eps_r : 거울 표면점
    GHOST = 2  # rho > t1 + eps_r : 반사 오류점(복원 대상)


@dataclass(frozen=True)
class SphereModel:
    """추정된(또는 알려진) 구면 거울: 중심 C, 반경 R, 그리고 선택적으로 테두리 축 v와
    반각 alpha로 주어지는 반사 영역(설계서 §6.9).

    반사 영역이 없으면 구의 앞면을 "확인되지 않음"으로 다룬다. 단, ``assume_full_sphere`` 를
    켜면 구 전체를 반사 영역으로 본다(구면을 알고 있는 실험 E1에서만 사용).
    """

    center: np.ndarray  # (3,) 구 중심 C [m]
    radius: float  # 곡률반경 R [m]
    axis: np.ndarray | None = None  # (3,) 테두리 축 v = (B − C)/|B − C| (단위벡터)
    alpha: float | None = None  # 반사 영역의 반각 [rad]
    assume_full_sphere: bool = False

    @property
    def has_region(self) -> bool:
        """반사 영역(axis, alpha)이 주어졌으면 True."""
        return self.axis is not None and self.alpha is not None

    def in_region(self, M: np.ndarray) -> np.ndarray:
        """구면 위의 점 M이 거울 캡(반사 영역) 안에 있으면 True를 반환한다.

        조건은 ((M − C)/R)·v ≥ cos(alpha)이다(설계서 §6.9).
        """
        if self.has_region:
            v = normalize(self.axis)
            # 1e-12: 영역 경계 위의 점이 부동소수점 오차로 빠지지 않게 하는 여유
            return ((M - self.center) / self.radius) @ v >= np.cos(self.alpha) - 1e-12
        return np.full(M.shape[:-1], bool(self.assume_full_sphere))


def ray_sphere_front(S: np.ndarray, d: np.ndarray, C: np.ndarray, R: float):
    """앞쪽 교점 t1 = (-B - sqrt(B^2 - 4K)) / 2 를 구한다(설계서 §4.5).

    광선 X(t) = S + t d 를 |X − C|^2 = R^2 에 대입한 t^2 + B t + K = 0 의 작은 근이다.

    반환:
        ``t1`` (광선이 구를 비껴가거나, 원점이 구 안에 있거나, 교점이 원점 뒤에 있으면 NaN),
        ``M = S + t1 d``, 그리고 바깥쪽 단위 법선 ``n = (M - C)/R`` (설계서 §4.6).
    """
    S = np.asarray(S, float)
    d = np.asarray(d, float)
    C = np.asarray(C, float)
    B = 2.0 * np.sum(d * (S - C), axis=-1)
    K = np.sum((S - C) ** 2, axis=-1) - R * R
    disc = B * B - 4.0 * K  # 판별식(음수면 교차하지 않음)
    with np.errstate(invalid="ignore"):
        t1 = (-B - np.sqrt(disc)) / 2.0
    # 유효 조건: 교차함, 원점이 구 바깥(K > 0), 교점이 원점 앞(t1 > 0)
    valid = (disc >= 0.0) & (K > 0.0) & (t1 > 0.0)
    t1 = np.where(valid, t1, np.nan)
    M = S + t1[..., None] * d
    n = (M - C) / R  # 기울기 벡터 ∇F = 2(M − C)를 정규화한 것과 같다
    return t1, M, n


def classify_by_range(rho: np.ndarray, t1: np.ndarray, eps_r: float) -> np.ndarray:
    """설계서 §6.11의 3분류를 한다(t1이 NaN이면 NOT_APPLICABLE).

    rho와 t1은 같은 형태이고 단위는 [m]이다. 반환값은 PointClass 값을 담은 정수 배열이다.
    """
    cls = np.full(np.shape(rho), PointClass.NOT_APPLICABLE, dtype=int)
    ok = np.isfinite(t1) & np.isfinite(rho)  # 귀환이 있고 반사 영역 안인 빔만 분류
    cls[ok & (rho < t1 - eps_r)] = PointClass.FRONT_NORMAL
    cls[ok & (np.abs(rho - t1) <= eps_r)] = PointClass.SURFACE
    cls[ok & (rho > t1 + eps_r)] = PointClass.GHOST
    return cls


__all__ = ["PointClass", "SphereModel", "ray_sphere_front", "classify_by_range"]
