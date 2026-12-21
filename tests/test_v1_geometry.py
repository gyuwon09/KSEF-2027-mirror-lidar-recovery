"""V1 — geometric unit tests (design §7.8) and the worked examples of design §4.9."""

import numpy as np
import pytest

from cmlr.correction import (
    PointClass, SphereModel, classify_by_range, ray_sphere_front, recover_plane, recover_sphere)
from cmlr.estimation.sphere_fit import fit_sphere_linear
from cmlr.geometry import householder, normalize, reflect
from cmlr.scene import Ball, Box, MirrorPart, PlaneMirror, Scene, SphereMirror
from cmlr.scene.presets import e1_scene, room
from cmlr.sensor import OusterOS1, Pose
from cmlr.sim import RayKind, trace

TOL = 1e-9


# ---------------------------------------------------------------------------
# Worked examples (design §4.9)
# ---------------------------------------------------------------------------
def test_example1_sphere_from_four_points():
    G = np.array([[0, 0, 1], [3, 0, 2], [-3, 0, 2], [0, 3, 2]], float)
    C, R, p = fit_sphere_linear(G)
    np.testing.assert_allclose(p, [0, 0, -12, 11], atol=1e-12)
    np.testing.assert_allclose(C, [0, 0, 6], atol=1e-12)
    assert R == pytest.approx(5.0, abs=1e-12)


def test_example2_recovery():
    S = np.zeros(3)
    d = np.array([0.0, 1.0, 0.0])
    model = SphereModel(center=np.array([0.5, 4.0, 0.0]), radius=1.0, assume_full_sphere=True)
    res = recover_sphere(S[None], d[None], np.array([5.0]), model)
    assert res.t1[0] == pytest.approx((8 - np.sqrt(3)) / 2, abs=1e-12)
    np.testing.assert_allclose(res.normal[0], [-0.5, -np.sqrt(3) / 2, 0], atol=1e-12)
    np.testing.assert_allclose(res.reflected_dir[0], [-np.sqrt(3) / 2, -0.5, 0], atol=1e-12)
    assert res.cls[0] == PointClass.GHOST
    np.testing.assert_allclose(res.point[0], [-1.6160254, 2.20096189, 0], atol=1e-7)
    # incidence angle 30°
    assert np.degrees(np.arccos(-d @ res.normal[0])) == pytest.approx(30.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Reflection identities (design §4.7)
# ---------------------------------------------------------------------------
def test_reflection_law_and_householder_equivalence():
    rng = np.random.default_rng(1)
    d = normalize(rng.normal(size=(1000, 3)))
    n = normalize(rng.normal(size=(1000, 3)))
    r = reflect(d, n)
    np.testing.assert_allclose(np.linalg.norm(r, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(-d * n, 1), np.sum(r * n, 1), atol=1e-12)  # θi = θr
    H = householder(n)
    np.testing.assert_allclose(np.einsum("nij,nj->ni", H, d), r, atol=1e-12)
    np.testing.assert_allclose(np.einsum("nij,njk->nik", H, H), np.broadcast_to(np.eye(3), H.shape), atol=1e-12)


def test_direct_return_condition_normal_incidence():
    """d = -n  =>  r = -d (design §4.3): the beam aimed at the sphere centre returns."""
    C, R = np.array([5.0, 1.0, 0.5]), 1.2
    d = normalize(C)
    t1, M, n = ray_sphere_front(np.zeros(3), d, C, R)
    np.testing.assert_allclose(n, -d, atol=1e-12)
    np.testing.assert_allclose(reflect(d, n), -d, atol=1e-12)


# ---------------------------------------------------------------------------
# Sensor model vs. the Ouster "Lidar Range to XYZ" equations
# ---------------------------------------------------------------------------
def test_ouster_ray_model_matches_range_to_xyz():
    lidar = OusterOS1()
    o, d = lidar.local_rays()
    assert o.shape == d.shape == (32, 1024, 3)
    np.testing.assert_allclose(np.linalg.norm(d, axis=-1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(o[..., :2], axis=-1), lidar.n_x, atol=1e-12)
    rng = np.random.default_rng(0)
    r_path = rng.uniform(0.5, 50.0, size=(32, 1024))
    xyz = lidar.range_to_xyz(r_path + lidar.range_offset)
    np.testing.assert_allclose(xyz, o + r_path[..., None] * d, atol=1e-10)
    alt = np.degrees(np.arcsin(d[:, 0, 2]))
    assert alt[0] == pytest.approx(22.5) and alt[-1] == pytest.approx(-22.5)
    assert np.diff(alt) == pytest.approx(np.full(31, -45 / 31))


def test_pose_transform():
    Q = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    S = np.array([1.0, 2.0, 3.0])
    b = OusterOS1().rays(Pose(Q, S))
    o, d = OusterOS1().local_rays()
    np.testing.assert_allclose(b.origins, o @ Q.T + S)
    np.testing.assert_allclose(b.dirs, d @ Q.T)


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
def test_box_and_ball_intersections():
    o = np.zeros((2, 3))
    d = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    t, n, _ = Box([5, 0, 0], [1, 1, 1]).intersect(o, d)
    assert t[0] == pytest.approx(4.0) and np.isinf(t[1])
    np.testing.assert_allclose(n[0], [-1, 0, 0])
    t, n, _ = Ball([0, 3, 0], 0.5).intersect(o, d)
    assert np.isinf(t[0]) and t[1] == pytest.approx(2.5)
    np.testing.assert_allclose(n[1], [0, -1, 0])


def test_sphere_mirror_parts():
    m = SphereMirror.from_apex([4, 0, 0], [-1, 0, 0], radius=1.0, half_width=0.4, frame_width=0.05)
    o = np.zeros((3, 3))
    rim_z = m.half_width + 0.02  # aims at the frame annulus
    B = m.rim_center
    d = normalize(np.array([[1, 0, 0], [B[0], 0, rim_z], [1, 0, 0.5]]))
    t, n, part = m.intersect(o, d)
    assert part[0] == MirrorPart.FRONT and t[0] == pytest.approx(4.0)
    np.testing.assert_allclose(n[0], [-1, 0, 0], atol=1e-12)
    assert part[1] == MirrorPart.FRAME
    assert np.isinf(t[2])  # passes above the mirror
    assert m.sagitta == pytest.approx(1 - np.sqrt(1 - 0.16))


# ---------------------------------------------------------------------------
# Ghost formation and recovery with the true sphere (design §4.2, §4.7)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def e1_trace():
    scene, mirror = e1_scene()
    return scene, mirror, trace(scene, OusterOS1().rays())


def test_ghost_formation(e1_trace):
    _, mirror, tr = e1_trace
    g = tr.ghost_mask
    assert g.sum() > 100
    M = tr.first_point[g]
    Pp = tr.measured_point[g]
    P = tr.true_point[g]
    t2 = tr.t2[g]
    np.testing.assert_allclose(Pp - M, t2[:, None] * tr.dirs[g], atol=TOL)  # P' - M = t2 d
    np.testing.assert_allclose(np.linalg.norm(Pp - M, axis=1), np.linalg.norm(P - M, axis=1), atol=TOL)
    np.testing.assert_allclose(np.linalg.norm(Pp - tr.origins[g], axis=1), tr.t1[g] + t2, atol=TOL)
    # mirror points lie on the cap
    np.testing.assert_allclose(np.linalg.norm(M - mirror.center, axis=1), mirror.radius, atol=TOL)
    assert mirror.in_cap(M).all()


def test_recovery_with_true_sphere_is_exact(e1_trace):
    _, mirror, tr = e1_trace
    model = SphereModel(mirror.center, mirror.radius, mirror.axis, mirror.alpha)
    res = recover_sphere(tr.origins, tr.dirs, tr.path_length, model)
    g = tr.ghost_mask
    assert (res.cls[g] == PointClass.GHOST).all()
    np.testing.assert_allclose(res.point[g], tr.true_point[g], atol=TOL)
    # beams that never meet the cap are left untouched
    other = ~g & np.isfinite(tr.path_length)
    np.testing.assert_allclose(res.point[other], tr.measured_point[other], atol=TOL)
    assert not (res.cls[other] == PointClass.GHOST).any()
    # the mirror-surface range of every mirror beam is classified as SURFACE
    surf = recover_sphere(tr.origins[g], tr.dirs[g], tr.t1[g], model)
    assert (surf.cls == PointClass.SURFACE).all()


def test_fermat_principle_independent_of_reflect(e1_trace):
    """Independent check of the reflection law (does not use reflect()): at the true
    mirror point M the path length |M - S| + |M - P| is stationary on the sphere,
    i.e. its gradient has no tangential component."""
    _, mirror, tr = e1_trace
    g = tr.ghost_mask
    S, M, P = tr.origins[g], tr.first_point[g], tr.true_point[g]
    n = (M - mirror.center) / mirror.radius
    grad = normalize(M - S) + normalize(M - P)
    tangential = grad - np.sum(grad * n, axis=1, keepdims=True) * n
    assert np.abs(tangential).max() < 1e-12


def test_escaping_reflection_gives_no_return():
    """Ideal specular mirror, nothing to hit after the bounce: no range is reported
    (it must not appear as a fake mirror-surface point)."""
    scene = Scene()
    scene.add(SphereMirror.from_apex([4, 0, 0], [-1, 0, 0], 1.0, 0.425))
    tr = trace(scene, OusterOS1().rays())
    esc = tr.kind == RayKind.MIRROR_NONE
    assert esc.sum() > 100
    assert np.isnan(tr.path_length[esc]).all()


def test_no_hold_when_region_is_known(e1_trace):
    _, mirror, tr = e1_trace
    res = recover_sphere(tr.origins, tr.dirs, tr.path_length,
                         SphereModel(mirror.center, mirror.radius, mirror.axis, mirror.alpha))
    assert not res.held.any()


def test_hold_policy_without_region(e1_trace):
    _, mirror, tr = e1_trace
    model = SphereModel(mirror.center, mirror.radius)  # region unknown
    res = recover_sphere(tr.origins, tr.dirs, tr.path_length, model)
    finite = np.isfinite(tr.path_length)
    np.testing.assert_allclose(res.point[finite], tr.measured_point[finite], atol=TOL)
    assert res.held[tr.ghost_mask].all()


def test_classification_table():
    t1 = np.array([5.0, 5.0, 5.0, np.nan])
    rho = np.array([4.0, 5.02, 7.0, 7.0])
    cls = classify_by_range(rho, t1, eps_r=0.05)
    assert list(cls) == [PointClass.FRONT_NORMAL, PointClass.SURFACE, PointClass.GHOST, PointClass.NOT_APPLICABLE]


# ---------------------------------------------------------------------------
# Planar mirror: Shadow Boxing form, and agreement with the sphere at large R
# ---------------------------------------------------------------------------
def test_plane_mirror_recovery_exact():
    scene = Scene()
    room(scene)
    # normal = u × v = (-1, 0, 0.2)/|.| faces the sensor (front side)
    pm = scene.add(PlaneMirror([3.0, 0.0, 0.3], [0, -1, 0], [0.2, 0, 1], 0.5, 0.4))
    assert pm.normal[0] < 0
    scene.add(Box([1.0, -3.0, 0.0], [0.3, 0.3, 0.8]))
    tr = trace(scene, OusterOS1().rays())
    g = tr.ghost_mask
    assert g.sum() > 50
    res = recover_plane(tr.origins[g], tr.dirs[g], tr.path_length[g], pm.center, pm.normal)
    np.testing.assert_allclose(res.point, tr.true_point[g], atol=TOL)


def test_sphere_recovery_tends_to_plane_for_large_radius():
    S = np.zeros((1, 3))
    d = normalize(np.array([[1.0, 0.1, 0.05]]))
    q, n = np.array([4.0, 0, 0]), np.array([-1.0, 0, 0])
    rho = np.array([7.0])
    plane = recover_plane(S, d, rho, q, n)
    big = SphereModel(q - 1e6 * n, 1e6, assume_full_sphere=True)
    sph = recover_sphere(S, d, rho, big)
    np.testing.assert_allclose(sph.point, plane.point, atol=1e-5)


# ---------------------------------------------------------------------------
# Sphere fitting (design §4.4)
# ---------------------------------------------------------------------------
def test_linear_fit_normalisation_invariance():
    rng = np.random.default_rng(10)
    v = normalize(rng.normal(size=(300, 3)))
    v = v[v[:, 0] > 0.9]  # shallow cap
    X = np.array([100.0, -50.0, 20.0]) + 1.5 * v + rng.normal(0, 0.005, v.shape)
    C1, R1, _ = fit_sphere_linear(X, normalise=True)
    C2, R2, _ = fit_sphere_linear(X, normalise=False)
    np.testing.assert_allclose(C1, C2, atol=1e-6)
    assert R1 == pytest.approx(R2, abs=1e-6)


def test_geometric_fit_exact_and_noisy():
    from cmlr.estimation.sphere_fit import fit_sphere_geometric

    rng = np.random.default_rng(11)
    C, R = np.array([1.0, 2.0, 3.0]), 1.0
    v = normalize(rng.normal(size=(20000, 3)))
    v = v[v[:, 0] > np.cos(np.radians(25))]  # ~940 points on a 25° cap
    fit = fit_sphere_geometric(C + R * v)
    np.testing.assert_allclose(fit.center, C, atol=1e-9)
    assert fit.radius == pytest.approx(R, abs=1e-9)
    # with noise the geometric fit is (nearly) unbiased, the linear one shrinks R
    errs_lin, errs_geo = [], []
    for k in range(50):
        X = C + R * v[:200] + rng.normal(0, 0.01, (200, 3))
        errs_lin.append(fit_sphere_linear(X)[1] - R)
        errs_geo.append(fit_sphere_geometric(X).radius - R)
    assert np.mean(errs_lin) < -0.05
    assert abs(np.mean(errs_geo)) < 0.02


def test_ray_fit_exact_and_consistent_under_beam_noise():
    """The ray-residual fit recovers the sphere exactly without noise and, unlike the
    orthogonal fit, stays (nearly) unbiased with range noise along the beams."""
    from cmlr.estimation.sphere_fit import fit_sphere_geometric, fit_sphere_ray

    rng = np.random.default_rng(13)
    C, R = np.zeros(3), 1.0
    S = np.array([5.0, 0.0, 0.0])
    u = rng.uniform(np.cos(np.radians(8.0)), 1.0, 5000)  # area-uniform 8° patch facing the sensor
    ph = rng.uniform(0.0, 2 * np.pi, 5000)
    v = np.c_[u, np.sqrt(1 - u * u) * np.cos(ph), np.sqrt(1 - u * u) * np.sin(ph)]
    M = C + R * v
    d = normalize(M - S)
    t = np.linalg.norm(M - S, axis=1)
    Sx = np.repeat(S[None], len(M), 0)
    fit = fit_sphere_ray(Sx, d, t, (C + [0.1, 0.05, 0], 1.2))
    np.testing.assert_allclose(fit.center, C, atol=1e-8)
    assert fit.radius == pytest.approx(R, abs=1e-8)
    R_odr, R_ray = [], []
    for _ in range(12):  # σ = 2 cm on a ~1 cm deep patch: compare the MEAN over repetitions
        rho = t + rng.normal(0, 0.02, len(t))
        odr = fit_sphere_geometric(Sx + rho[:, None] * d)
        R_odr.append(odr.radius)
        R_ray.append(fit_sphere_ray(Sx, d, rho, (odr.center, odr.radius)).radius)
    # R = 1/curvature is right-skewed for a ~1 cm deep patch, so compare medians
    assert np.median(R_odr) < 0.8  # orthogonal fit collapses (beam-direction noise)
    assert abs(np.median(R_ray) - R) < 0.1  # ray fit: no such bias
