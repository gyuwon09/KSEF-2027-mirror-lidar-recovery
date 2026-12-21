"""Ouster OS1-32 Rev6의 빔 기하 모델이다(설계서 §4.1, §7.2).

출처
----
* OS1 Rev 06 데이터시트(FW v2.2.x, 2021-12-18): 32채널, 수직 시야각 45°
  (+22.5° .. -22.5°), 10/20 Hz에서 512/1024/2048열, 최소 측정 거리 0.3 m.
* Ouster 센서 문서 "Lidar Range to XYZ": 엔코더 각
  θ_e = 2π(1 - j/W), 빔 수평각 오프셋 θ_a = -2π·az/360, 빔 고도각
  φ = 2π·alt/360, 빔 원점 오프셋 n = (n_x, n_z)에 대해

      x = (r - |n|) cos(θ_e + θ_a) cos φ + n_x cos θ_e
      y = (r - |n|) sin(θ_e + θ_a) cos φ + n_x sin θ_e
      z = (r - |n|) sin φ + n_z

  이다. 즉 센서가 보고하는 측정 거리 r은 빔 원점에서 잰 경로 길이에 |n|을 더한 값이다.

가정한 값(OS1-32에 대해 공개되지 않음, 설계서 §13 U3)
------------------------------------------------------
* 빔 고도각은 45° 시야각 안에서 균일 간격이고, 빔 수평각 오프셋은 0이다.
* n_x = 15.806 mm, n_z = 0 (Ouster HTTP API 문서의 예시 값).

좌표계
------
모델은 Ouster *라이다 좌표계*(X는 엔코더 각 0 방향, Z는 위쪽)에서 계산한다.
:class:`Pose` 가 이를 월드 좌표계로 옮긴다: X = Q x + S (설계서 §6.6).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Pose:
    """라이다 좌표계에서 월드 좌표계로의 강체 변환 X = Q x + S 이다.

    ``Q``는 3×3 회전행렬, ``S``는 월드 좌표계에서의 라이다 원점 위치[m]이다.
    """

    Q: np.ndarray = field(default_factory=lambda: np.eye(3))
    S: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def apply_points(self, x: np.ndarray) -> np.ndarray:
        """점 ``x``(형상 (..., 3))를 월드 좌표계로 옮긴다(회전 후 평행이동)."""
        return x @ np.asarray(self.Q).T + np.asarray(self.S)

    def apply_dirs(self, d: np.ndarray) -> np.ndarray:
        """방향벡터 ``d``(형상 (..., 3))를 월드 좌표계로 옮긴다(회전만 적용)."""
        return d @ np.asarray(self.Q).T


@dataclass
class RayBundle:
    """한 프레임의 빔 묶음으로, Ouster 거리 영상과 같은 배열(H행 × W열)로 놓인다.

    ``origins``/``dirs``는 빔마다의 원점과 단위 방향벡터(월드 좌표계)이며 형상은 (H, W, 3)이다.
    ``range_offset``은 |n|으로, 센서가 빔 원점에서 잰 경로 길이에 더하는 상수[m]이다.
    """

    origins: np.ndarray
    dirs: np.ndarray
    range_offset: float

    @property
    def shape(self) -> tuple[int, int]:
        """거리 영상 크기 (H, W) = (채널 수, 열 수)이다."""
        return self.origins.shape[:2]


@dataclass
class OusterOS1:
    """Ouster OS1의 빔 기하이다(기본값: OS1-32 Rev6, 1024×10 모드).

    각도는 도[°], 길이는 m 단위이다. ``beam_azimuth_deg``는 채널별 빔 수평각 오프셋이며,
    주지 않으면 0으로 둔다(설계서 §13 U3의 가정).
    """

    channels: int = 32
    columns: int = 1024
    frame_rate_hz: float = 10.0
    vfov_top_deg: float = 22.5
    vfov_bottom_deg: float = -22.5
    beam_azimuth_deg: np.ndarray | None = None
    n_x: float = 0.015806  # 빔 원점 오프셋 15.806 mm (Ouster 문서 예시 값)
    n_z: float = 0.0
    min_range: float = 0.3  # 데이터시트의 최소 측정 거리 [m]

    def __post_init__(self) -> None:
        if self.beam_azimuth_deg is None:
            self.beam_azimuth_deg = np.zeros(self.channels)
        self.beam_azimuth_deg = np.asarray(self.beam_azimuth_deg, dtype=float)

    # ----- 내부 파라미터 -------------------------------------------------
    @property
    def beam_altitude_deg(self) -> np.ndarray:
        """채널별 빔 고도각[°]이며 가장 위 빔이 먼저 온다(균일 간격 가정)."""
        return np.linspace(self.vfov_top_deg, self.vfov_bottom_deg, self.channels)

    @property
    def range_offset(self) -> float:
        """|n|: 라이다 원점에서 빔 원점까지의 거리[m]이다."""
        return float(np.hypot(self.n_x, self.n_z))

    def encoder_angles(self) -> np.ndarray:
        """열 j마다의 엔코더 각 θ_e = 2π(1 - j/W) [rad]이다. 형상은 (W,)이다."""
        j = np.arange(self.columns)
        return 2.0 * np.pi * (1.0 - j / self.columns)

    def column_times(self, t0: float = 0.0) -> np.ndarray:
        """프레임 안에서 각 열의 이상화된 측정 시각[s]이다(열 사이 간격 1/(W·f))."""
        return t0 + np.arange(self.columns) / (self.columns * self.frame_rate_hz)

    # ----- 광선 -----------------------------------------------------------
    def local_rays(self) -> tuple[np.ndarray, np.ndarray]:
        """라이다 좌표계에서의 빔 원점과 단위 방향벡터를 반환한다. 형상은 각각 (H, W, 3)이다."""
        # 열 방향 각은 (1, W), 채널 방향 각은 (H, 1)로 두어 (H, W)로 브로드캐스트
        th_e = self.encoder_angles()[None, :]
        th_a = -np.radians(self.beam_azimuth_deg)[:, None]
        phi = np.radians(self.beam_altitude_deg)[:, None]
        th = th_e + th_a
        # 방향은 엔코더 각에 빔 수평각 오프셋을 더한 θ_e + θ_a 로 정한다
        dirs = np.stack(
            [np.cos(th) * np.cos(phi), np.sin(th) * np.cos(phi), np.sin(phi) * np.ones_like(th)],
            axis=-1,
        )
        # 빔 원점은 엔코더 각 θ_e 만으로 회전하는 오프셋 (n_x cos θ_e, n_x sin θ_e, n_z)
        ones = np.ones((self.channels, 1))
        origins = np.stack(
            [self.n_x * np.cos(th_e) * ones, self.n_x * np.sin(th_e) * ones, self.n_z * np.ones_like(th)],
            axis=-1,
        )
        return origins, dirs

    def rays(self, pose: Pose | None = None) -> RayBundle:
        """센서 자세 ``pose``(생략 시 원점·무회전)에서 한 프레임의 빔 묶음을 월드 좌표계로 만든다."""
        pose = pose or Pose()
        o, d = self.local_rays()
        return RayBundle(pose.apply_points(o), pose.apply_dirs(d), self.range_offset)

    # ----- 거리 잡음 ----------------------------------------------------------
    @staticmethod
    def range_precision(r: np.ndarray) -> np.ndarray:
        """Rev6 데이터시트의 1σ 거리 정밀도[m]이다(반사율 10 % 램버트 표면, 1024×10 모드).

        0.3–1 m: 0.7 cm, 1–20 m: 1 cm, 20–50 m: 2 cm, 50 m 초과: 5 cm.
        """
        r = np.asarray(r, dtype=float)
        return np.select([r < 1.0, r < 20.0, r < 50.0], [0.007, 0.01, 0.02], default=0.05)

    # ----- Ouster 변환식 (광선 모델 검증용) ---------------------------------
    def range_to_xyz(self, reported_range: np.ndarray) -> np.ndarray:
        """Ouster "Lidar Range to XYZ" 식으로 라이다 좌표계의 점을 구한다. NaN 거리는 NaN으로 남는다.

        인자:
            reported_range: 센서가 보고한 측정 거리 r [m], 형상 (H, W).
        반환:
            라이다 좌표계의 점 [m], 형상 (H, W, 3).
        """
        r = np.asarray(reported_range, dtype=float)
        th_e = self.encoder_angles()[None, :]
        th_a = -np.radians(self.beam_azimuth_deg)[:, None]
        phi = np.radians(self.beam_altitude_deg)[:, None]
        # 보고 거리에서 |n|을 빼면 빔 원점에서의 경로 길이가 된다
        rr = r - self.range_offset
        x = rr * np.cos(th_e + th_a) * np.cos(phi) + self.n_x * np.cos(th_e)
        y = rr * np.sin(th_e + th_a) * np.cos(phi) + self.n_x * np.sin(th_e)
        z = rr * np.sin(phi) + self.n_z
        return np.stack([x, y, z], axis=-1)
