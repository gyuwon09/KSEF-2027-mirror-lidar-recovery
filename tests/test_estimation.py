"""Stages 1–2: dual-return split, DBSCAN, Sphere RANSAC and the sphere estimation chain."""

import numpy as np
import pytest

from cmlr.correction import PointClass, SphereModel, recover_observations
from cmlr.estimation import PipelineParams, estimate_sphere
from cmlr.estimation.clustering import dbscan
from cmlr.estimation.sphere_ransac import ransac_sphere
from cmlr.preprocessing import Observations, split_returns
from cmlr.scene.presets import e1_scene
from cmlr.sensor import OusterOS1
from cmlr.sim import ReturnModel, ReturnType, compose_returns, trace


def test_split_uses_range_not_storage_order():
    S = np.zeros((3, 3))
    d = np.tile([1.0, 0, 0], (3, 1))
    rho = np.array([[2.0, 5.0, 3.0], [5.0, 2.0, np.nan]])  # strongest-first storage, any order
    obs = Observations(S, d, rho, np.ones_like(rho), np.zeros(3, int), np.arange(3))
    sp = split_returns(obs, tau=0.5)
    np.testing.assert_allclose(sp.rho_near, [2.0, 2.0, 3.0])
    np.testing.assert_allclose(sp.rho_far, [5.0, 5.0, 3.0])
    assert sp.dual.tolist() == [True, True, False]
    assert sp.single.tolist() == [False, False, True]
    obs.rho[1, 0] = 2.3  # separation below tau: not a candidate
    assert not split_returns(obs, tau=0.5).dual[0]


def test_dbscan_two_clusters_and_noise():
    rng = np.random.default_rng(0)
    a = rng.normal([0, 0, 0], 0.05, (50, 3))
    b = rng.normal([3, 0, 0], 0.05, (40, 3))
    noise = np.array([[10.0, 10, 10], [-10.0, 5, 0]])
    lab = dbscan(np.r_[a, b, noise], eps=0.3, min_pts=3)
    assert len(set(lab[:50])) == 1 and len(set(lab[50:90])) == 1
    assert lab[0] != lab[50] and lab[0] >= 0 and lab[50] >= 0
    assert (lab[90:] == -1).all()


def test_ransac_rejects_outliers():
    rng = np.random.default_rng(1)
    C, R = np.array([1.0, 2.0, 0.5]), 1.5
    u = rng.normal(size=(300, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    u = u[u[:, 0] > 0.6]  # a cap
    X = C + R * u + rng.normal(0, 0.005, (len(u), 3))
    out = rng.uniform(-1, 3, (40, 3))
    res = ransac_sphere(np.r_[X, out], eps_s=0.02, rng=rng, n_iter=500)
    assert res is not None
    assert res.inliers[: len(X)].mean() > 0.95
    assert res.inliers[len(X):].mean() < 0.15
    assert abs(res.radius - R) < 0.1


@pytest.fixture(scope="module")
def e1_obs():
    scene, mirror = e1_scene()
    tr = trace(scene, OusterOS1().rays())
    rng = np.random.default_rng(0)
    frames = [compose_returns(scene, tr, ReturnModel("B"), rng) for _ in range(5)]
    gt = np.concatenate([f.gt_type.reshape(2, -1) for f in frames], axis=1)
    return Observations.from_frames(frames), gt, mirror, tr, scene.objects.index(mirror)


def test_pipeline_estimates_sphere_with_pure_surface_set(e1_obs):
    obs, gt, mirror, _, _ = e1_obs
    est = estimate_sphere(obs, PipelineParams(), np.random.default_rng(0))
    assert est.ok and est.n_clusters >= 1
    k = np.array([np.flatnonzero(np.isclose(obs.rho[:, b], r))[0]
                  for b, r in zip(est.surface_beams, est.surface_rho)])
    purity = np.mean(gt[k, est.surface_beams] == ReturnType.MIRROR_SURFACE)
    assert purity > 0.99
    ray = est.fits["ray"]
    assert abs(ray.radius - mirror.radius) / mirror.radius < 0.03
    assert np.linalg.norm(ray.center - mirror.center) < 0.02


def test_region_mask_recovery_with_estimated_sphere(e1_obs):
    obs, gt, mirror, tr, mi = e1_obs
    est = estimate_sphere(obs, PipelineParams(), np.random.default_rng(0))
    W = tr.origins.reshape(-1, 3).shape[0]
    region = np.tile(np.asarray(tr.obj1).reshape(-1) == mi, len(obs.S) // W)  # oracle: beams hitting the mirror
    model = SphereModel(est.fits["ray"].center, est.fits["ray"].radius)
    rec = recover_observations(obs, model, region, eps_r=0.05)
    ghost = gt == ReturnType.GHOST
    assert np.mean(rec.cls[ghost] == PointClass.GHOST) > 0.98
    # nothing outside the region is touched
    assert (rec.cls[:, ~region] == PointClass.NOT_APPLICABLE).all()


def test_multiview_augmentation_excludes_rim_frame():
    """M4 review regression: with several views the angular hull is built around an estimated
    centre; without the margin the rim frame (just outside the cap) entered the surface set
    (median 24 frame beams at R = 1 m) and pulled the ray fit (frame at ~47° incidence)."""
    from cmlr.geometry import rotation_z
    from cmlr.scene.primitives import MirrorPart
    from cmlr.sensor import Pose

    scene, mirror = e1_scene(radius=1.0)
    lidar = OusterOS1()
    rng = np.random.default_rng(3)
    frames, views, parts = [], [], []
    for v, phi in enumerate((0.0, 20.0, -20.0)):
        Q = rotation_z(np.radians(phi))
        pivot = np.array([mirror.apex[0], mirror.apex[1], 0.0])
        tr = trace(scene, lidar.rays(Pose(Q=Q, S=pivot - Q @ pivot)))
        for _ in range(3):
            frames.append(compose_returns(scene, tr, ReturnModel("B"), rng))
            views.append(v)
            parts.append(np.asarray(tr.part1).reshape(-1))
    obs = Observations.from_frames(frames, views=views)
    part = np.concatenate(parts)
    est = estimate_sphere(obs, PipelineParams(), np.random.default_rng(5))
    assert est.ok and est.n_augmented > 0
    assert (part[est.surface_beams] == MirrorPart.FRAME).sum() <= 2
