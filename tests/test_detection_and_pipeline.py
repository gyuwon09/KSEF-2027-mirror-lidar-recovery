"""Stage 3 and the full pipeline: rim (reflecting-region) estimation, transmissive controls,
mirror discrimination and the decision chain."""

import numpy as np
import pytest

from cmlr.correction import PointClass, SphereModel, recover_sphere
from cmlr.detection.discrimination import discriminate
from cmlr.detection.rim import RegionParams, estimate_region
from cmlr.estimation import PipelineParams, estimate_sphere
from cmlr.pipeline import process
from cmlr.preprocessing import Observations
from cmlr.scene.presets import e1_scene, e4_scene
from cmlr.sensor import OusterOS1, Pose
from cmlr.sim import RayKind, ReturnModel, ReturnType, compose_returns, trace

LIDAR = OusterOS1()
POSE = Pose(np.eye(3), np.zeros(3))


def frames(scene, n=5, model="B", seed=0):
    tr = trace(scene, LIDAR.rays(POSE))
    rng = np.random.default_rng(seed)
    return tr, [compose_returns(scene, tr, ReturnModel(model), rng) for _ in range(n)]


def test_rim_from_frame_recovers_cap():
    scene, mirror = e1_scene(radius=1.0)
    _, fr = frames(scene)
    obs = Observations.from_frames(fr)
    est = estimate_sphere(obs, PipelineParams(), np.random.default_rng(1))
    reg = estimate_region(obs, mirror.center, mirror.radius, est.surface_beams, RegionParams(margin=0.0))
    assert reg.ok
    # the fitted circle runs through the frame annulus [w, w + 3 cm]
    assert mirror.half_width - 0.005 <= reg.radius <= mirror.half_width + 0.035
    assert np.degrees(np.arccos(reg.axis @ mirror.axis)) < 2.0
    # restoring with this region moves no normal return and keeps (almost) every ghost
    gt = np.concatenate([f.gt_type.reshape(2, -1) for f in fr], axis=1)
    model = SphereModel(mirror.center, mirror.radius, reg.axis, reg.alpha)
    cls = np.array([recover_sphere(obs.S, obs.d, obs.rho[k], model, 0.05).cls for k in range(2)])
    valid = np.isfinite(obs.rho)
    ghost = (gt == ReturnType.GHOST) & valid
    pred = (cls == PointClass.GHOST) & valid
    assert (pred & ~ghost).sum() == 0
    assert (pred & ghost).sum() / ghost.sum() > 0.9


def test_whole_sphere_moves_background():
    """Without a region, beams passing beside the mirror are 'restored' by mistake (why §6.9 exists)."""
    scene, mirror = e1_scene(radius=1.0)
    _, fr = frames(scene, n=1)
    obs = Observations.from_frames(fr)
    gt = fr[0].gt_type.reshape(2, -1)
    model = SphereModel(mirror.center, mirror.radius, assume_full_sphere=True)
    cls = np.array([recover_sphere(obs.S, obs.d, obs.rho[k], model, 0.05).cls for k in range(2)])
    assert ((cls == PointClass.GHOST) & (gt != ReturnType.GHOST) & np.isfinite(obs.rho)).sum() > 100


def test_no_frame_model_A_region_errs_on_the_safe_side():
    """Model A without a rim frame: nothing marks the rim. The boundary of the near-normal
    surface patch is itself a circle on the sphere and may be taken as a rim; the region is
    then smaller than the cap (ghosts outside it are left), but it never covers background.
    (With model B the outer edge of the surface returns is the rim itself.)"""
    scene, mirror = e1_scene(radius=1.0, frame_width=0.0)
    _, fr = frames(scene, n=5, model="A")
    obs = Observations.from_frames(fr)
    near = np.nanmin(np.where(np.isfinite(obs.rho), obs.rho, np.inf), axis=0)
    dist = np.linalg.norm(obs.points(near) - mirror.center, axis=1) - mirror.radius
    surf = np.flatnonzero((np.isfinite(obs.rho).sum(0) == 2) & (np.abs(dist) < 0.03))
    assert surf.size >= 3
    reg = estimate_region(obs, mirror.center, mirror.radius, surf)
    assert (not reg.ok) or reg.radius <= mirror.half_width + 0.01


def test_glass_cap_returns_are_real_points():
    scene, cap = e4_scene("glass_cap", radius=1.0)
    tr, fr = frames(scene, n=1)
    through = tr.kind == RayKind.TRANSMIT_OBJECT
    assert through.sum() > 150
    # the object behind the glass is recorded at its true position, never as a ghost
    f = fr[0]
    assert not (f.gt_type == ReturnType.GHOST).any()
    far = (f.gt_type == ReturnType.DIRECT) & through[None]
    meas = f.points()
    assert np.nanmax(np.linalg.norm(meas[far] - f.gt_point[far], axis=-1)) < 0.1
    assert (f.gt_type == ReturnType.TRANSMIT_SURFACE).sum() > 150  # model B surface returns


@pytest.mark.parametrize("kind,expect_mirror", [("mirror", True), ("glass_cap", False)])
def test_discrimination_with_known_geometry(kind, expect_mirror):
    scene, obj = e4_scene(kind, radius=1.0)
    _, fr = frames(scene)
    obs = Observations.from_frames(fr)
    d = discriminate(obs, SphereModel(obj.center, obj.radius, obj.axis, obj.alpha), 0.05)
    assert d.decided and d.is_mirror == expect_mirror
    assert d.q > 0.5  # q alone does not separate a mirror from glass


def test_system_leaves_scene_without_mirror_unchanged():
    scene, _ = e4_scene("none")
    _, fr = frames(scene, n=2, model="A")
    res = process([fr])
    assert res.status == "no_sphere"
    assert not (res.cls == PointClass.GHOST).any() and not res.held.any()


def test_system_holds_flat_glass():
    """A flat glass pane gives a nearly flat 'sphere' that passes the sufficiency rule; the
    curvature test (z >= 5) must hold it instead of restoring (found in E4, M5)."""
    scene, _ = e4_scene("glass_pane")
    _, fr = frames(scene, n=5, model="B", seed=205)
    res = process([fr], seed=205)
    assert res.status in ("not_curved", "insufficient", "no_sphere")
    assert not (res.cls == PointClass.GHOST).any()
