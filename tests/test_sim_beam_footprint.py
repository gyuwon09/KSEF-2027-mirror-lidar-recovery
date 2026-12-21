"""Simulator: teddy-bear primitive and the L3 beam-footprint model."""

import numpy as np

from cmlr.scene.primitives import Ball, InfinitePlane, Material, Rectangle, Scene
from cmlr.scene.teddy import PART_BASE, Ellipsoid, TeddyBear, teddy_scene
from cmlr.sensor.ouster_model import OusterOS1, Pose
from cmlr.sim.beam import BeamFootprint, compose_footprint, trace_footprint
from cmlr.sim.returns import ReturnModel, ReturnType, compose_returns


def _rays(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    o = rng.normal(0, 0.05, (n, 3)) + np.array([-3.0, 0.0, 0.0])
    d = rng.normal(0, 0.15, (n, 3)) + np.array([1.0, 0.0, 0.0])
    return o, d / np.linalg.norm(d, axis=1, keepdims=True)


def test_ellipsoid_with_equal_radii_is_a_ball():
    o, d = _rays()
    e = Ellipsoid([0.2, -0.1, 0.05], [0.5, 0.5, 0.5])
    b = Ball([0.2, -0.1, 0.05], 0.5)
    te, ne = e.intersect(o, d)
    tb, nb, _ = b.intersect(o, d)
    hit = np.isfinite(tb)
    assert hit.sum() > 500
    assert np.array_equal(np.isfinite(te), hit)
    assert np.allclose(te[hit], tb[hit], atol=1e-9)
    assert np.allclose(ne[hit], nb[hit], atol=1e-9)


def test_ellipsoid_normal_is_the_surface_gradient():
    o, d = _rays()
    R = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    r = np.array([0.6, 0.3, 0.2])
    e = Ellipsoid([0.0, 0.0, 0.0], r, R)
    t, n = e.intersect(o, d)
    hit = np.isfinite(t)
    p = o[hit] + t[hit, None] * d[hit]
    q = p @ R  # local coordinates
    assert np.allclose(np.sum((q / r) ** 2, axis=1), 1.0, atol=1e-9)
    g = (q / r**2) @ R.T
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    assert np.allclose(np.abs(np.sum(g * n[hit], axis=1)), 1.0, atol=1e-9)
    assert np.all(np.sum(n[hit] * d[hit], axis=1) < 0)  # faces the ray


def test_teddy_parts_and_reflectivity():
    bear = TeddyBear([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], height=1.3)
    o = np.array([[-3.0, 0.0, y] for y in np.linspace(-0.95, 0.35, 60)])
    d = np.tile([1.0, 0.0, 0.0], (len(o), 1))
    t, n, part = bear.intersect(o, d)
    hit = np.isfinite(t)
    assert hit.mean() > 0.8  # a vertical line through the middle of the bear
    refl = bear.reflectivity_for(part[hit])
    assert set(np.round(refl, 2)) <= {0.45, 0.60, 0.05}
    assert np.all(part >= PART_BASE)
    assert len(bear.describe()) == len(bear.parts)


def test_l3_without_footprint_matches_l2():
    """With no divergence and no aperture every sub-ray is the centre beam: same returns as L2."""
    scene, mirror, _ = teddy_scene(1.0)
    pose = Pose()
    fp = BeamFootprint(divergence_fwhm_deg=0.0, exit_diameter_fwhm=0.0, n_sub=3)
    ft = trace_footprint(scene, OusterOS1(), pose, fp)
    model = ReturnModel("B", range_noise=False, false_alarm_rate=0.0, quantization=0.0)
    f3 = compose_footprint(scene, ft, model, np.random.default_rng(0))
    f2 = compose_returns(scene, ft.center, model, np.random.default_rng(0))
    for f in (f2, f3):
        assert (f.gt_type == ReturnType.GHOST).sum() > 50
    both = (f2.range_mm > 0) & (f3.range_mm > 0) & (f2.gt_type == f3.gt_type)
    assert both.sum() > 0.99 * (f2.range_mm > 0).sum()
    assert np.allclose(f2.gt_path[both], f3.gt_path[both], atol=1e-9)
    assert np.nanmax(np.abs(f3.purity - 1.0)) < 1e-12


def test_l3_mixed_pixel_lies_between_two_close_surfaces():
    """A beam on the edge of a panel 0.2 m in front of a wall returns one peak in between."""
    scene = Scene()
    scene.add(InfinitePlane([6.0, 0, 0], [-1, 0, 0], Material(0.5), name="wall"))
    lidar = OusterOS1()
    ft0 = trace_footprint(scene, lidar, Pose(), BeamFootprint(n_sub=1, divergence_fwhm_deg=0.0, exit_diameter_fwhm=0.0))
    az = np.arctan2(ft0.center.dirs[..., 1], ft0.center.dirs[..., 0])
    row = 16
    cols = np.flatnonzero(np.abs(az[row]) < np.radians(3.0))
    edge_y = np.tan(az[row, cols[len(cols) // 2]]) * 5.8  # panel edge on one beam axis
    scene.add(Rectangle([5.8, edge_y - 1.0, 0.0], [0, 1, 0], [0, 0, 1], 1.0, 2.0, Material(0.5), name="panel"))
    model = ReturnModel("none", range_noise=False, false_alarm_rate=0.0, quantization=0.0)
    ft = trace_footprint(scene, lidar, Pose(), BeamFootprint(n_sub=32))
    f = compose_footprint(scene, ft, model, np.random.default_rng(0))
    rho = f.path_length()[:, row, cols]
    mixed = (f.purity[:, row, cols] < 1.0) & np.isfinite(rho)
    assert mixed.any()
    dist = rho[mixed] * np.abs(ft.center.dirs[row, cols][np.nonzero(mixed)[1], 0])
    assert np.all((dist > 5.80) & (dist < 6.0))
