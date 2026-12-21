"""k-d 트리를 이용한 DBSCAN(Ester et al., 1996) 군집화(설계서 §6.3).

반경 ``eps`` 안의 이웃 수(자기 자신 포함)가 ``min_pts`` 미만이고 어떤 핵심점에서도
도달할 수 없는 점은 -1(잡음)로 표시한다. 이런 고립점은 버리지 않고 호출한 쪽에서
보관한다(설계서 §6.3: 고립점은 나중에 다시 검사한다).

구현은 모든 점의 이웃 목록을 저장하지 않는다. 점이 조밀하면(예: 거울이 센서 1 m 앞에 있어
거울 전체가 반경 ``eps`` 안에 드는 경우) 이웃 목록이 점 수의 제곱만큼 커지기 때문이다.
대신 다음 세 단계로 **교과서식 너비 우선 탐색 구현과 똑같은 번호**를 만든다.

1. 핵심점 판정: ``min_pts``번째 최근접 이웃이 ``eps`` 안에 있는가.
2. 핵심점끼리의 연결 성분: 한 변이 eps/√3인 격자 칸 안의 점은 서로 eps 안에 있으므로 칸 단위로
   묶고, 이웃 칸 사이에는 eps 안의 핵심점 쌍이 하나라도 있는지만 검사한다(합집합-찾기).
   성분 번호는 각 성분에서 가장 작은 점 번호의 순서로 붙인다(너비 우선 구현에서 군집을 여는 순서).
3. 경계점: 핵심점이 아닌 점은 이웃이 ``min_pts``개 미만이라 이웃 목록이 짧다. eps 안의 핵심점이
   속한 군집 가운데 번호가 가장 작은 것에 넣는다(너비 우선 구현에서 먼저 도달하는 군집).
"""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.spatial import cKDTree


def _find(parent: np.ndarray, i: int) -> int:
    """합집합-찾기의 대표 원소를 찾는다(경로 압축)."""
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        parent[i], i = root, parent[i]
    return root


def dbscan(X: np.ndarray, eps: float, min_pts: int) -> np.ndarray:
    """점 집합 X에 DBSCAN을 적용해 점마다 군집 번호를 붙인다.

    인자:
        X: (N, 3) 점 좌표 [m]
        eps: 이웃 반경 [m] (거리 ≤ eps 이면 이웃)
        min_pts: 핵심점이 되기 위한 최소 이웃 수(자기 자신 포함)
    반환:
        (N,) 정수 군집 번호. 0부터 차례로 붙이며, 잡음은 -1이다.
    """
    X = np.asarray(X, float)
    n = len(X)
    labels = np.full(n, -1)
    if n == 0:
        return labels
    tree = cKDTree(X)
    bound = np.nextafter(eps, np.inf)  # query는 거리 < bound 만 돌려주므로, 거리 = eps 도 포함하게 한다

    # 1) 핵심점: 자기 자신을 포함해 min_pts번째로 가까운 점이 eps 안에 있으면 핵심점이다.
    if min_pts <= 1:
        core = np.ones(n, bool)
    elif min_pts > n:
        core = np.zeros(n, bool)
    else:
        d, _ = tree.query(X, k=[min_pts], distance_upper_bound=bound)
        core = np.isfinite(d[:, 0])
    ci = np.flatnonzero(core)

    if ci.size:
        # 2) 핵심점의 연결 성분(합집합-찾기). 칸 크기 eps/√3 → 같은 칸의 두 점은 eps 안에 있다.
        h = eps / np.sqrt(3.0)
        keys = np.floor(X[ci] / h).astype(np.int64)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        cells = [ci[inv == c] for c in range(len(uniq))]  # 칸별 핵심점 번호(오름차순)
        cell_of = {tuple(k): c for c, k in enumerate(uniq)}
        parent = np.arange(len(uniq))
        reach = 2  # eps는 칸 √3개 길이이므로, 칸 번호 차가 2 이하인 칸끼리만 이웃일 수 있다
        offsets = [o for o in product(range(-reach, reach + 1), repeat=3) if o > (0, 0, 0)]
        trees = {}
        for a, ka in enumerate(uniq):
            for o in offsets:
                b = cell_of.get((ka[0] + o[0], ka[1] + o[1], ka[2] + o[2]))
                if b is None:
                    continue
                ra, rb = _find(parent, a), _find(parent, b)
                if ra == rb:
                    continue
                tb = trees.get(b)
                if tb is None:
                    tb = trees[b] = cKDTree(X[cells[b]])
                d, _ = tb.query(X[cells[a]], k=1, distance_upper_bound=bound)
                if np.isfinite(d).any():
                    parent[max(ra, rb)] = min(ra, rb)
        root = np.array([_find(parent, c) for c in range(len(uniq))])
        # 성분 번호: 성분 안에서 가장 작은 점 번호의 순서
        comp_min = {}
        for c in range(len(uniq)):
            r = root[c]
            m = cells[c][0]
            if r not in comp_min or m < comp_min[r]:
                comp_min[r] = m
        order = sorted(comp_min, key=comp_min.get)
        cid_of_root = {r: k for k, r in enumerate(order)}
        labels[ci] = np.array([cid_of_root[r] for r in root])[inv]

        # 3) 경계점: eps 안의 핵심점 군집 중 가장 작은 번호.
        border = np.flatnonzero(~core)
        if border.size:
            for i, nb in zip(border, tree.query_ball_point(X[border], eps)):
                lab = labels[nb][core[nb]]
                if lab.size:
                    labels[i] = lab.min()
    return labels
