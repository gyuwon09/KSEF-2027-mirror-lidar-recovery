"""테두리 빔 필터(cmlr.estimation.edge_filter)의 단위 시험."""

from __future__ import annotations

import numpy as np

from cmlr.estimation.edge_filter import band_width, edge_band_keep, footprint_angle


def _keep(M, rho=4.0, **kw):
    H, W = M.shape
    pix = np.arange(H * W)
    args = dict(exit_diameter=9.5e-3, divergence_deg=0.18, col_spacing_deg=360 / W, row_spacing_deg=45 / 31)
    args.update(kw)
    return edge_band_keep(M.reshape(-1), np.full(H * W, rho), np.zeros(H * W, int), pix, (H, W), **args).reshape(H, W)


def test_footprint_and_band_width_match_hand_calculation():
    # 4 m: D = 9.5 mm + 2·4·tan(0.09°) = 22.07 mm, β = 0.316°; 1.1 m: D = 12.96 mm, β = 0.675°
    b4, b11 = np.degrees(footprint_angle(np.array([4.0, 1.1]), 9.5e-3, 0.18))
    assert abs(b4 - 0.316) < 2e-3 and abs(b11 - 0.675) < 2e-3
    col = np.radians(360 / 1024)
    assert band_width(np.radians([0.316, 0.675, 1.35]), col).tolist() == [1, 1, 2]
    assert band_width(np.array([np.nan]), col).tolist() == [0]


def test_erosion_removes_one_ring_of_a_block():
    M = np.zeros((32, 64), bool)
    M[10:20, 20:40] = True
    K = _keep(M)  # nv = nh = 1
    expect = np.zeros_like(M)
    expect[11:19, 21:39] = True
    assert np.array_equal(K, expect)


def test_columns_wrap_around_and_rows_do_not():
    M = np.zeros((32, 64), bool)
    M[0:6, :] = True  # 모든 열 → 열 방향으로는 경계가 없다
    M[:, 30] = False
    K = _keep(M)
    assert not K[0].any()  # 0행은 영상 밖(행 방향)이 M 밖이므로 빠진다
    assert K[1:5, 0].all() and K[1:5, 63].all()  # 0열과 63열은 서로 이웃(주기 경계)
    assert not K[:, 29].any() and not K[:, 31].any()


def test_non_candidates_never_kept_and_thin_ring_removed():
    M = np.zeros((32, 64), bool)
    M[5:25, 10] = True  # 폭 1열의 고리(테두리 가장자리 이중 귀환 모양)
    assert not _keep(M).any()
