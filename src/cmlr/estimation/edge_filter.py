"""테두리 빔 필터: 빔 발자국이 Dual Return 영역의 경계를 넘을 수 있는 후보를 구면 추정에서 뺀다.

배경(실험 E5, ``experiments/e5_beam_width/README.md`` §3.4)
    실제 빔은 지름이 있다. 빔이 거울 테두리 프레임에 걸치면 한쪽은 프레임에서, 다른 쪽은 뒤쪽
    (벽 또는 거울 경유)에서 돌아와 Dual Return이 된다. 이 빔의 가까운 귀환은 거울 면이 아니라
    프레임 위의 점(참 구면 바깥 약 1 cm)인데도 거울 표면 후보로 들어가 반경을 9–21% 크게 만든다.
    폭 없는 빔(L2)에서는 프레임에 닿은 빔이 단일 귀환만 내므로 이 문제가 없었다.

방법
    한 프레임의 범위 영상에서 Dual Return 빔의 집합을 M이라 하자. 빔 (i, j)의 가까운 귀환 거리가
    ρ일 때 데이터시트의 빔 크기로 발자국의 각지름 β(ρ)를 구하고(:func:`footprint_angle`),
    발자국 반지름 β/2가 몇 칸의 빔 간격에 걸치는지를 n = ⌈β / (2Δ)⌉로 센다(열·행 따로).
    빔 (i, j)는 그 (2n_v+1) × (2n_h+1) 이웃이 **모두** M에 들어 있을 때만 후보로 남긴다.
    즉 M을 빔마다 크기가 다른 직사각형 구조 요소로 침식(erosion)한다. 경계의 위치는 이웃한 두 빔
    사이 어디든 될 수 있으므로, 발자국이 경계에 닿을 가능성이 있는 빔은 모두 뺀다(보수적 규칙).

    - 열 방향은 360° 회전이므로 범위 영상의 양 끝 열이 이어진다(주기 경계).
    - 행 방향의 영상 밖은 M에 들지 않는 것으로 본다.
    - 필터는 후보 선별에만 쓰고, 측정값과 복원 대상은 바꾸지 않는다.

매개변수는 모두 센서 데이터시트와 센서 모형에서 정한다(평가용 데이터로 조정하지 않는다).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion


def footprint_angle(rho: np.ndarray, exit_diameter: float, divergence_deg: float, scale: float = 1.0) -> np.ndarray:
    """거리 ρ에서 빔 발자국의 각지름 β [rad]를 센서에서 본 값으로 돌려준다.

    발자국 지름 D(ρ) = D₀ + 2ρ·tan(θ_div / 2)이고, β = 2·atan(D / (2ρ))이다.
    ``scale``은 D에 곱하는 배율이다(1 = 데이터시트의 반치폭 FWHM).
    """
    rho = np.asarray(rho, float)
    D = scale * (exit_diameter + 2.0 * rho * np.tan(np.radians(divergence_deg) / 2.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2.0 * np.arctan(D / (2.0 * rho))


def band_width(beta: np.ndarray, spacing_rad: float) -> np.ndarray:
    """발자국 반지름 β/2가 걸칠 수 있는 빔 간격 수 n = ⌈β / (2Δ)⌉ (정수, NaN이면 0)."""
    n = np.ceil(np.asarray(beta, float) / (2.0 * spacing_rad))
    return np.where(np.isfinite(n), n, 0).astype(int)


def _erode(M: np.ndarray, nv: int, nh: int) -> np.ndarray:
    """M (H, W)을 (2nv+1) × (2nh+1) 직사각형으로 침식한다. 열은 주기 경계, 행 밖은 M 밖으로 본다."""
    if nv == 0 and nh == 0:
        return M.copy()
    padded = np.concatenate([M[:, -nh:], M, M[:, :nh]], axis=1) if nh else M
    E = binary_erosion(padded, structure=np.ones((2 * nv + 1, 2 * nh + 1), bool), border_value=0)
    return E[:, nh:nh + M.shape[1]] if nh else E


def edge_band_keep(dual: np.ndarray, rho_near: np.ndarray, frame: np.ndarray, pixel: np.ndarray,
                   image_shape: tuple, exit_diameter: float, divergence_deg: float,
                   col_spacing_deg: float, row_spacing_deg: float, scale: float = 1.0) -> np.ndarray:
    """테두리 빔 필터를 통과하는 빔을 표시한다.

    인자:
        dual: (N,) Dual Return 후보 여부(집합 M)
        rho_near: (N,) 가까운 귀환의 측정 거리 [m]
        frame, pixel: (N,) 프레임 번호와 프레임 안의 픽셀 번호(= 행 × W + 열)
        image_shape: 범위 영상 크기 (H, W)
        exit_diameter [m], divergence_deg [°]: 데이터시트 빔 크기(반치폭)
        col_spacing_deg, row_spacing_deg: 열(방위각)·행(고도각) 빔 간격 [°]
        scale: 발자국 지름 배율(1 = 반치폭)
    반환:
        (N,) bool. 후보이면서 발자국 이웃이 모두 후보인 빔만 True.
    """
    H, W = image_shape
    dual = np.asarray(dual, bool)
    keep = np.zeros(dual.shape, bool)
    beta = footprint_angle(rho_near, exit_diameter, divergence_deg, scale)
    nh_all = band_width(beta, np.radians(col_spacing_deg))
    nv_all = band_width(beta, np.radians(row_spacing_deg))
    for f in np.unique(frame[dual]):
        idx = np.flatnonzero(frame == f)
        M = np.zeros(H * W, bool)
        M[pixel[idx]] = dual[idx]
        M = M.reshape(H, W)
        sel = idx[dual[idx]]
        # 빔마다 띠 폭이 다를 수 있으므로, 나오는 (nv, nh) 조합마다 한 번씩 침식한다.
        pairs = np.stack([nv_all[sel], nh_all[sel]], axis=1)
        for nv, nh in np.unique(pairs, axis=0):
            E = _erode(M, int(nv), int(nh)).reshape(-1)
            s = sel[(pairs[:, 0] == nv) & (pairs[:, 1] == nh)]
            keep[s] = E[pixel[s]]
    return keep


__all__ = ["footprint_angle", "band_width", "edge_band_keep"]
