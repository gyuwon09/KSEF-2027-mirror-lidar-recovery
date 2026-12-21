"""시뮬레이터와 알고리즘이 함께 쓰는 작은 기하 보조 함수 모음이다."""

from __future__ import annotations

import numpy as np


def normalize(v: np.ndarray, axis: int = -1) -> np.ndarray:
    """``v``를 ``axis`` 방향으로 길이 1이 되도록 나눈 벡터를 반환한다."""
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=axis, keepdims=True)


def reflect(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    """반사 법칙 r = d - 2 (d·n) n 으로 반사 방향벡터를 구한다(설계서 §4.7).

    ``d``와 ``n``은 마지막 축에 벡터 성분을 두고 서로 브로드캐스트된다.
    ``n``은 단위 법선이어야 하며, 법선의 부호(안/바깥)는 결과에 영향을 주지 않는다.
    """
    return d - 2.0 * np.sum(d * n, axis=-1, keepdims=True) * n


def householder(n: np.ndarray) -> np.ndarray:
    """단위 법선 ``n``(형상 (..., 3))에 대한 하우스홀더 행렬 H = I - 2 n n^T 를 반환한다.

    H는 법선 ``n``을 가진 접평면에 대한 거울 대칭이며, H d 는 :func:`reflect` 와 같은 결과이다.
    반환 형상은 (..., 3, 3)이다.
    """
    n = np.asarray(n, dtype=float)
    # 바깥곱 n n^T 를 배치 차원(...)마다 계산
    return np.eye(3) - 2.0 * n[..., :, None] * n[..., None, :]


def rotation_z(angle_rad: float) -> np.ndarray:
    """Z축 둘레로 ``angle_rad``[rad]만큼 회전하는 3×3 회전행렬을 반환한다(오른손 법칙)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_y(angle_rad: float) -> np.ndarray:
    """Y축 둘레로 ``angle_rad``[rad]만큼 회전하는 3×3 회전행렬을 반환한다(오른손 법칙)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_x(angle_rad: float) -> np.ndarray:
    """X축 둘레로 ``angle_rad``[rad]만큼 회전하는 3×3 회전행렬을 반환한다(오른손 법칙)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def direction_from_angles(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """수평각 a, 수직각 e[도]로부터 단위 방향벡터 (cos e cos a, cos e sin a, sin e)를 만든다(설계서 §4.1)."""
    a, e = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
