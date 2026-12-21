"""DBSCAN 구현이 교과서식 너비 우선 탐색 구현과 같은 번호를 내는지 확인한다(설계서 §6.3)."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from cmlr.estimation.clustering import dbscan


def _reference_dbscan(X, eps, min_pts):
    """이웃 목록을 모두 저장하는 원래 구현(2026-12-21까지 사용). 결과 비교용 기준이다."""
    X = np.asarray(X, float)
    n = len(X)
    labels = np.full(n, -1)
    if n == 0:
        return labels
    nbrs = cKDTree(X).query_ball_point(X, eps)
    core = np.array([len(nb) >= min_pts for nb in nbrs])
    cid = 0
    for i in range(n):
        if labels[i] != -1 or not core[i]:
            continue
        labels[i] = cid
        q = deque(nbrs[i])
        while q:
            j = q.popleft()
            if labels[j] == -1:
                labels[j] = cid
                if core[j]:
                    q.extend(nbrs[j])
        cid += 1
    return labels


def test_dbscan_matches_reference_on_random_sets():
    rng = np.random.default_rng(1)
    for t in range(200):
        n = int(rng.integers(0, 300))
        k = int(rng.integers(1, 6))
        eps = float(rng.uniform(0.05, 0.6))
        X = np.concatenate([rng.normal(rng.uniform(-2, 2, 3), rng.uniform(0.02, 0.5), (n // 3 + 1, 3))
                            for _ in range(3)])[:n]
        if t % 4 == 0 and n:
            X = np.round(X / 0.05) * 0.05  # 격자 위의 점: 거리가 정확히 eps인 쌍과 중복점
        assert np.array_equal(dbscan(X, eps, k), _reference_dbscan(X, eps, k))


def test_dbscan_dense_set_is_one_cluster():
    # 거울 전체가 eps 안에 드는 조밀한 경우(센서 가까이 둔 거울). 원래 구현은 이웃 목록이 N^2으로 커진다.
    rng = np.random.default_rng(0)
    X = rng.uniform(-0.4, 0.4, (20000, 3)) * [1, 1, 0.02]
    labels = dbscan(X, 0.3, 3)
    assert labels.min() == 0 and labels.max() == 0
