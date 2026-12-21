"""여러 번 촬영(cmlr.sim.capture) 시험."""

import numpy as np
import pytest

from cmlr.geometry import rotation_z
from cmlr.scene.presets import e1_scene
from cmlr.sensor import OusterOS1, Pose
from cmlr.sim import ReturnModel, capture, compose_returns, line_poses, look_at_pose, orbit_poses, trace
from cmlr.sim.capture import trace_views


@pytest.fixture(scope="module")
def scene_mirror():
    return e1_scene(radius=1.0)


def test_orbit_matches_experiment_view_pose():
    """실험 E3의 시점 정의(원점 센서를 꼭짓점 수직축 둘레로 phi 회전)와 같다."""
    apex = np.array([4.0, 0.5, 0.3])
    pivot = np.array([apex[0], apex[1], 0.0])
    for phi, pose in zip((0.0, 20.0, -30.0), orbit_poses(apex, (0.0, 20.0, -30.0))):
        Q = rotation_z(np.radians(phi))
        np.testing.assert_allclose(pose.Q, Q, atol=1e-15)
        np.testing.assert_allclose(pose.S, pivot + Q @ (np.zeros(3) - pivot), atol=1e-15)


def test_orbit_keeps_distance_and_facing():
    """회전해도 대상까지의 수평 거리가 같고, 센서 정면이 계속 대상을 향한다."""
    target = np.array([3.0, -1.0, 0.4])
    start = look_at_pose(np.array([0.0, 0.0, 0.0]), target)
    for pose in orbit_poses(target, (0.0, 15.0, -40.0), start):
        v = (target - pose.S)[:2]
        assert np.linalg.norm(v) == pytest.approx(np.hypot(3.0, 1.0))
        fwd = (np.asarray(pose.Q) @ np.array([1.0, 0.0, 0.0]))[:2]
        assert np.dot(fwd, v / np.linalg.norm(v)) == pytest.approx(1.0)


def test_line_poses():
    start = Pose(Q=rotation_z(0.3), S=np.array([1.0, 2.0, 0.0]))
    ps = line_poses(start, np.array([0.0, 0.5, 0.0]), 4)
    assert len(ps) == 4
    np.testing.assert_allclose(ps[3].S, [1.0, 3.5, 0.0])
    for p in ps:
        np.testing.assert_allclose(p.Q, start.Q)


def test_capture_reproduces_manual_loop(scene_mirror):
    """같은 난수 상태에서 기존 실험 루프(시점마다 추적, 프레임마다 합성)와 비트 단위로 같다."""
    scene, mirror = scene_mirror
    poses = orbit_poses(mirror.apex, (0.0, 20.0))
    lidar = OusterOS1()
    rng = np.random.default_rng(5)
    manual = []
    for p in poses:
        tr = trace(scene, lidar.rays(p))
        manual += [compose_returns(scene, tr, ReturnModel("B"), rng) for _ in range(2)]
    s = capture(scene, poses, 2, ReturnModel("B"), np.random.default_rng(5))
    assert s.n_frames == 4 and list(s.view_ids) == [0, 0, 1, 1] and list(s.frame_ids) == [0, 1, 0, 1]
    for a, b in zip(manual, s.frames):
        np.testing.assert_array_equal(a.range_mm, b.range_mm)
        np.testing.assert_array_equal(a.signal, b.signal)
        np.testing.assert_array_equal(a.gt_type, b.gt_type)
    # 반복 프레임은 잡음만 다르다: 기하(빔)는 같고 측정 거리는 다르다
    np.testing.assert_array_equal(s.frames[0].dirs, s.frames[1].dirs)
    assert not np.array_equal(s.frames[0].range_mm, s.frames[1].range_mm)


def test_session_helpers(scene_mirror):
    scene, mirror = scene_mirror
    poses = orbit_poses(mirror.apex, (0.0, 20.0, -20.0))
    traces = trace_views(scene, poses)
    s = capture(scene, poses, [3, 1, 2], ReturnModel("B"), np.random.default_rng(1), traces=traces)
    assert [len(f) for f in s.frames_by_view] == [3, 1, 2]
    assert s.frames_of(2) == s.frames[4:6]
    H, W = s.frames[0].range_mm.shape[1:]
    assert s.observations(n_views=1).rho.shape == (2, 3 * H * W)
    assert s.observations(views=[0, 2]).rho.shape == (2, 5 * H * W)
    assert s.observations().rho.shape == (2, 6 * H * W)
    mi = scene.objects.index(mirror)
    reg = s.region(0, mi)
    assert reg.shape == (H * W,) and reg.sum() > 100  # 시점 0에서 거울 앞면에 맞은 빔
    assert s.region(0, mi, part=None).sum() >= reg.sum()  # 테두리 포함


def test_capture_rejects_bad_arguments(scene_mirror):
    scene, mirror = scene_mirror
    poses = orbit_poses(mirror.apex, (0.0, 20.0))
    with pytest.raises(ValueError):
        capture(scene, poses, [1, 2, 3])
    with pytest.raises(ValueError):
        capture(scene, poses, 1, physics="L9")
    with pytest.raises(ValueError):
        capture(scene, poses, 1, physics="L3", traces=[None, None])
