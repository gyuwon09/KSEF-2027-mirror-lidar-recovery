"""V2–V4 — simulator validation of the return model (design §7.8) and dual-return composition.

V2 and V3 check that the implementation reproduces the datasheet values it was
calibrated on (implementation check, not an independent physical validation).
"""

import dataclasses

import numpy as np
import pytest

from cmlr.correction import PointClass, SphereModel, recover_plane
from cmlr.geometry import normalize
from cmlr.scene import Box, InfinitePlane, Material, PlaneMirror, Scene, SphereMirror
from cmlr.scene.presets import e1_scene, room
from cmlr.sensor import OusterOS1
from cmlr.sim import (DetectionCalibration, RayKind, ReturnModel, ReturnType, compose_returns,
                      divergence_factor, trace)

NO_FA = dict(false_alarm_rate=0.0)


def wall_scene(distance, reflectivity=0.10):
    s = Scene()
    s.add(InfinitePlane([distance, 0, 0], [-1, 0, 0], Material(reflectivity), name="wall"))
    return s


def sub_trace(tr, mask):
    """Keep only the beams in ``mask`` (as a 1 x n range image) to speed up Monte Carlo."""
    kw = {}
    for f in dataclasses.fields(tr):
        a = getattr(tr, f.name)
        kw[f.name] = a[mask][None] if isinstance(a, np.ndarray) else a
    return type(tr)(**kw)


def near_normal_beams(tr, max_deg=1.0):
    cos = np.abs(np.sum(tr.dirs * tr.normal1, axis=-1))
    return (tr.kind == RayKind.DIRECT) & (cos >= np.cos(np.radians(max_deg)))


# ---------------------------------------------------------------------------
# V2: range noise statistics vs datasheet precision (relative error <= 5 %)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("distance,sigma", [(0.6, 0.007), (10.0, 0.010), (30.0, 0.020)])
def test_v2_range_precision(distance, sigma):
    lidar = OusterOS1()
    scene = wall_scene(distance, reflectivity=0.5)
    tr = trace(scene, lidar.rays())
    sub = sub_trace(tr, near_normal_beams(tr, 20.0))
    errs = []
    rng = np.random.default_rng(1)
    for _ in range(60):
        fr = compose_returns(scene, sub, ReturnModel(**NO_FA), rng, lidar)
        ok = fr.valid[0]
        errs.append((fr.path_length()[0] - fr.gt_path[0])[ok])
    e = np.concatenate(errs)
    assert e.size > 10_000
    assert abs(e.mean()) < 3 * sigma / np.sqrt(e.size) + 1e-4  # unbiased
    assert e.std() == pytest.approx(sigma, rel=0.05)
    # 1 mm quantisation of the reported range
    assert np.all(fr.range_mm[fr.valid] == np.round(fr.range_mm[fr.valid]))


# ---------------------------------------------------------------------------
# V3: detection probability of a 10 % target vs datasheet (±2 %p)
# ---------------------------------------------------------------------------
def test_v3_calibration_constants():
    c = DetectionCalibration()
    assert c.probability(0.1 / 45**2) == pytest.approx(0.90, abs=1e-12)
    assert c.probability(0.1 / 55**2) == pytest.approx(0.50, abs=1e-12)
    assert c.sigma / c.threshold == pytest.approx(0.3853, abs=1e-4)


@pytest.mark.parametrize("distance,p_expected", [(45.0, 0.90), (55.0, 0.50)])
def test_v3_detection_end_to_end(distance, p_expected):
    lidar = OusterOS1()
    scene = wall_scene(distance, 0.10)
    tr = trace(scene, lidar.rays())
    sub = sub_trace(tr, near_normal_beams(tr, 1.0))  # beams within 1° of the wall normal
    rng = np.random.default_rng(2)
    hits = n = 0
    for _ in range(5000):
        fr = compose_returns(scene, sub, ReturnModel(**NO_FA), rng, lidar)
        hits += int(fr.valid[0].sum())
        n += fr.valid.shape[-1]
    assert n >= 20_000
    assert hits / n == pytest.approx(p_expected, abs=0.02)


def test_false_alarm_rate():
    lidar = OusterOS1()
    scene = Scene()  # empty: only false alarms can appear
    tr = trace(scene, lidar.rays())
    rng = np.random.default_rng(3)
    n_fa = sum(int((compose_returns(scene, tr, ReturnModel(), rng, lidar).gt_type == ReturnType.FALSE_ALARM).sum())
               for _ in range(100))
    expected = 1e-4 * 32 * 1024 * 100
    assert abs(n_fa - expected) < 4 * np.sqrt(expected)


# ---------------------------------------------------------------------------
# Dual-return composition
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def e1():
    scene, mirror = e1_scene()
    return scene, mirror, trace(scene, OusterOS1().rays())


def test_strongest_first_order_and_ground_truth(e1):
    scene, mirror, tr = e1
    fr = compose_returns(scene, tr, ReturnModel("B", **NO_FA), np.random.default_rng(4))
    both = fr.valid[0] & fr.valid[1]
    assert both.sum() > 100
    assert np.all(fr.signal[0][both] >= fr.signal[1][both])
    # storage order follows signal, not range: with a weakly scattering mirror surface
    # (rho_m = 0.0015) the surface is the stronger return on some beams and the ghost on
    # others, so both orders occur in one frame (the reason §6.2 compares ranges).
    fr2 = compose_returns(scene, tr, ReturnModel("B", rho_m=0.0015, **NO_FA), np.random.default_rng(4))
    both2 = fr2.valid[0] & fr2.valid[1]
    near_first = both2 & (fr2.range_mm[0] < fr2.range_mm[1])
    far_first = both2 & (fr2.range_mm[0] > fr2.range_mm[1])
    assert near_first.sum() >= 5 and far_first.sum() >= 5
    # ground-truth points: surface returns lie on the cap, ghosts carry the true object point
    surf = fr.gt_type == ReturnType.MIRROR_SURFACE
    np.testing.assert_allclose(np.linalg.norm(fr.gt_point[surf] - mirror.center, axis=-1), mirror.radius, atol=1e-9)
    gh = fr.gt_type == ReturnType.GHOST
    tp = np.broadcast_to(tr.true_point, fr.gt_point.shape)
    np.testing.assert_allclose(fr.gt_point[gh], tp[gh], atol=1e-9)


def test_model_A_surface_only_near_normal_incidence(e1):
    scene, mirror, tr = e1
    fr = compose_returns(scene, tr, ReturnModel("A", **NO_FA), np.random.default_rng(5))
    surf = (fr.gt_type == ReturnType.MIRROR_SURFACE).any(0)
    inc = np.degrees(np.arccos(np.abs(np.sum(tr.dirs * tr.normal1, -1))))
    assert surf.sum() > 0
    assert np.all(inc[surf] <= 10.0)
    assert surf.sum() == int(((inc <= 10.0) & tr.ghost_mask).sum())  # p_dir = 1


def test_model_none_gives_no_dual_returns_on_mirror(e1):
    scene, mirror, tr = e1
    fr = compose_returns(scene, tr, ReturnModel("none", **NO_FA), np.random.default_rng(6))
    assert not (fr.valid[1] & tr.ghost_mask).any()


def test_merging_of_close_returns():
    """A false alarm 10 cm in front of a wall cannot be separated from it."""
    lidar = OusterOS1()
    scene = wall_scene(5.0, 0.5)
    tr = trace(scene, lidar.rays())
    fr = compose_returns(scene, tr, ReturnModel(false_alarm_rate=1.0, false_alarm_max_range=5.0 + 1e-9,
                                                min_separation=0.5), np.random.default_rng(7), lidar)
    both = fr.valid[0] & fr.valid[1]
    d = np.abs(fr.path_length()[0] - fr.path_length()[1])[both]
    assert np.all(d >= 0.5 - 0.05)  # only separable pairs survive (noise ~1 cm)


def test_divergence_factor_limits():
    t1 = np.array([4.0, 4.0, 4.0])
    assert divergence_factor(t1, np.array([0.0, 4.0, 1e12]), np.array([1.0] * 3)) == pytest.approx(
        [1.0, 0.04, 1 / 81], rel=1e-6)
    assert divergence_factor(t1, np.array([4.0] * 3), np.array([np.inf] * 3)) == pytest.approx([1, 1, 1])


def test_divergence_factor_matches_ray_traced_jacobian():
    """Independent check of G: trace a ray tube from the object point P back via the
    sphere to the receiver plane. Plane mirror: dA = (t1+t2)² dΩ, so G = (t1+t2)²/|det J|."""
    from cmlr.geometry import reflect

    R, C, S = 1.0, np.zeros(3), np.array([5.0, 0.0, 0.0])

    def hit(o, u):
        oc = o - C
        b, c = u @ oc, oc @ oc - R * R
        M = o + (-b - np.sqrt(b * b - c)) * u
        return M, (M - C) / R

    for beta in np.radians([0.5, 15.0, 30.0, 45.0, 55.0]):
        d = normalize(R * np.array([np.cos(beta), np.sin(beta), 0.0]) - S)
        M, n = hit(S, d)
        t1 = np.linalg.norm(M - S)
        inc = np.arccos(-d @ n)
        for t2 in (1.0, 4.0, 10.0):
            P = M + t2 * reflect(d, n)
            u0 = normalize(M - P)

            def land(u):
                Mi, ni = hit(P, u)
                r = reflect(u, ni)
                return Mi + ((S - Mi) @ -d) / (r @ -d) * r

            e1 = normalize(np.cross(u0, [0, 0, 1.0]))
            e2 = np.cross(u0, e1)
            h = 1e-7
            J = np.c_[(land(normalize(u0 + h * e1)) - land(u0)) / h, (land(normalize(u0 + h * e2)) - land(u0)) / h]
            q1 = normalize(np.cross(-d, [0, 0, 1.0]))
            q2 = np.cross(-d, q1)
            detJ = abs(np.linalg.det(np.array([[J[:, 0] @ q1, J[:, 1] @ q1], [J[:, 0] @ q2, J[:, 1] @ q2]])))
            G_num = (t1 + t2) ** 2 / detJ
            assert divergence_factor(t1, t2, R, inc) == pytest.approx(G_num, rel=1e-4)


def test_ghost_weaker_than_plane_mirror_equivalent(e1):
    """Same geometry with G switched off gives a stronger ghost (convex mirror spreads the beam)."""
    scene, mirror, tr = e1
    a = compose_returns(scene, tr, ReturnModel("none", **NO_FA, range_noise=False), np.random.default_rng(8))
    b = compose_returns(scene, tr, ReturnModel("none", use_divergence=False, **NO_FA, range_noise=False),
                        np.random.default_rng(8))
    assert (b.gt_type == ReturnType.GHOST).sum() >= (a.gt_type == ReturnType.GHOST).sum()


# ---------------------------------------------------------------------------
# V4: planar mirror (Shadow Boxing setting), qualitative reproduction
# ---------------------------------------------------------------------------
def test_v4_plane_mirror_qualitative():
    scene = Scene()
    room(scene)
    # mirror turned 12° about z: incidence 2.6°–24.8°, so only part of it is within θ_max = 10°
    a = np.radians(12.0)
    c = np.array([3.0, 0.0, 0.3])
    pm = scene.add(PlaneMirror(c, [np.sin(a), -np.cos(a), 0], [0, 0, 1], 0.5, 0.5, name="mirror"))
    tgt = c + 2.6 * np.array([-np.cos(2 * a), -np.sin(2 * a), 0])  # on the reflected central ray
    scene.add(Box([tgt[0], tgt[1], -0.2], [0.3, 0.3, 0.8], material=Material(0.6), name="target"))
    tr = trace(scene, OusterOS1().rays())
    fr = compose_returns(scene, tr, ReturnModel("A", **NO_FA), np.random.default_rng(9))
    mirror_beams = tr.kind == RayKind.MIRROR_OBJECT
    surf = (fr.gt_type == ReturnType.MIRROR_SURFACE).any(0)
    gh = fr.gt_type == ReturnType.GHOST
    # (1) mirror-surface returns are a small minority of the mirror beams
    assert 0 < surf.sum() < 0.5 * mirror_beams.sum()
    # (2) every ghost lies behind the mirror plane
    P = fr.points()[gh]
    assert np.all((P - pm.center) @ pm.normal < 0)
    # (3) the ghost of the target exists and global Householder recovery puts it back
    ghost_target = gh & (np.broadcast_to(tr.obj2, gh.shape) == len(scene.objects) - 1)
    assert ghost_target.sum() > 0
    S = fr.origins[None].repeat(2, 0)[ghost_target]
    d = fr.dirs[None].repeat(2, 0)[ghost_target]
    rho = fr.path_length()[ghost_target]
    res = recover_plane(S, d, rho, pm.center, pm.normal)
    err = np.linalg.norm(res.point - fr.gt_point[ghost_target], axis=1)
    assert (res.cls == PointClass.GHOST).all()
    assert np.median(err) < 0.03


def test_snr_scaled_precision_only_degrades_weak_returns(e1):
    scene, mirror, tr = e1
    base = dict(surface_model="none", **NO_FA)
    a = compose_returns(scene, tr, ReturnModel(**base), np.random.default_rng(12))
    b = compose_returns(scene, tr, ReturnModel(**base, snr_scaled_precision=True), np.random.default_rng(12))
    gh = (a.gt_type == ReturnType.GHOST) & (b.gt_type == ReturnType.GHOST)
    ea = np.abs(a.path_length() - a.gt_path)[gh]
    eb = np.abs(b.path_length() - b.gt_path)[gh]
    assert np.all(eb >= ea - 1.5e-3)  # same noise draw, only scaled up (1 mm quantisation)
    assert np.median(eb) > 1.5 * np.median(ea)  # convex-mirror ghosts are weak
