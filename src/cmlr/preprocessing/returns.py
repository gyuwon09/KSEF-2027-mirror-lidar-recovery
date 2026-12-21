"""센서 관측값과 Dual Return의 가까운 귀환/먼 귀환 분류(설계서 §6.2).

알고리즘은 센서가 실제로 내보내는 값만 본다. 빔마다 원점 S와 단위 방향 d(보정된 빔
기하와 알려진 센서 자세)가 있고, 측정 거리는 최대 두 개이며 신호가 센 순서로 저장된다.
측정 거리는 값끼리 직접 비교하며, 저장 순서는 쓰지 않는다.

두 귀환의 거리 차가 tau보다 큰 빔을 *Dual Return 빔*이라 한다. 그 가까운 귀환 G는
거울 표면점 후보이고, 먼 귀환 P′는 반사 오류점 후보이다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Observations:
    """하나 이상의 프레임에 있는 모든 빔을 (프레임, 픽셀) 순으로 펼친 관측값. 정답 정보는 담지 않는다."""

    S: np.ndarray  # (N, 3) 빔 원점(월드 좌표계) [m]
    d: np.ndarray  # (N, 3) 빔 단위 방향(월드 좌표계)
    rho: np.ndarray  # (2, N) 빔 원점에서 잰 편도 측정 거리 ρ [m]; NaN = 귀환 없음
    signal: np.ndarray  # (2, N) 각 귀환의 신호 세기(검출 임계값 S_th 단위)
    frame: np.ndarray  # (N,) 프레임 번호
    pixel: np.ndarray  # (N,) 프레임 안에서의 1차원 픽셀 번호
    view: np.ndarray | None = None  # (N,) 시점 번호(다중 시점, 설계서 §6.6)
    image_shape: tuple | None = None  # 프레임 하나의 범위 영상 크기 (H 행, W 열); 픽셀 번호 = 행 × W + 열

    @classmethod
    def from_frames(cls, frames, views=None) -> "Observations":
        """Dual Return 프레임들을 하나의 관측값으로 쌓는다. ``views``: 프레임별 시점 번호(기본값: 모두 0)."""
        S, d, rho, sig, fr, px, vw = [], [], [], [], [], [], []
        for k, f in enumerate(frames):
            # range_mm: (2, H, W) — 귀환 2개 × 빔 행(H) × 방위각 열(W)
            H, W = f.range_mm.shape[1:]
            S.append(f.origins.reshape(-1, 3))
            d.append(f.dirs.reshape(-1, 3))
            # path_length(): 빔 원점 기준 편도 경로 길이 [m], 귀환이 없으면 NaN
            rho.append(f.path_length().reshape(2, -1))
            sig.append(f.signal.reshape(2, -1))
            fr.append(np.full(H * W, k))
            px.append(np.arange(H * W))
            vw.append(np.full(H * W, 0 if views is None else views[k]))
        return cls(np.concatenate(S), np.concatenate(d), np.concatenate(rho, 1), np.concatenate(sig, 1),
                   np.concatenate(fr), np.concatenate(px), np.concatenate(vw), (H, W))

    @property
    def view_ids(self) -> np.ndarray:
        """(N,) 빔별 시점 번호. 시점 정보가 없으면 모두 0이다."""
        return self.view if self.view is not None else np.zeros(len(self.S), int)

    @property
    def n_valid(self) -> np.ndarray:
        """빔별 귀환 수(0, 1 또는 2)."""
        return np.sum(np.isfinite(self.rho), axis=0)

    def points(self, r: np.ndarray) -> np.ndarray:
        """빔마다 측정 거리 하나 r (N,)을 받아 측정점 S + r d (N, 3)을 돌려준다."""
        return self.S + r[:, None] * self.d


@dataclass
class ReturnSplit:
    """빔별 가까운 귀환/먼 귀환과 Dual Return·단일 귀환 표시."""

    rho_near: np.ndarray  # (N,) 유효한 측정 거리 중 작은 값 ρ_near [m](귀환이 없으면 NaN)
    rho_far: np.ndarray  # (N,) 유효한 측정 거리 중 큰 값 ρ_far [m](귀환이 하나면 ρ_near와 같음)
    dual: np.ndarray  # (N,) 두 귀환이 있고 Δρ > tau: G = 가까운 귀환(표면 후보), P′ = 먼 귀환
    single: np.ndarray  # (N,) 귀환이 정확히 하나(단일 귀환 보강용으로 보관, 설계서 §6.2)


def split_returns(obs: Observations, tau: float) -> ReturnSplit:
    """빔마다 두 귀환을 측정 거리 순으로 정렬하고 Dual Return 빔을 표시한다.

    인자:
        tau: Dual Return으로 볼 최소 거리 차 Δρ [m]
    """
    # 저장 순서는 신호 세기순이므로 거리 값을 직접 비교한다. 귀환 없음(NaN)은 ±inf로 바꿔
    # min/max에서 제외한다.
    with np.errstate(invalid="ignore"):
        near = np.nanmin(np.where(np.isfinite(obs.rho), obs.rho, np.inf), axis=0)
        far = np.nanmax(np.where(np.isfinite(obs.rho), obs.rho, -np.inf), axis=0)
    nv = obs.n_valid
    # 귀환이 전혀 없는 빔은 ±inf 대신 NaN으로 되돌린다.
    near = np.where(nv > 0, near, np.nan)
    far = np.where(nv > 0, far, np.nan)
    dual = (nv == 2) & (far - near > tau)
    return ReturnSplit(near, far, dual, nv == 1)


__all__ = ["Observations", "ReturnSplit", "split_returns"]
