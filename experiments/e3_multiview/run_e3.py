"""E3 — conditional multi-view integration (design §6.5–6.6, RQ4). Data generation.

For every run the sensor scans the mirror from a fixed schedule of viewpoints,
obtained by rotating the sensor about the vertical axis through the mirror apex:
    view order  0°, +20°, -20°, +30°, -30°   (design §7.5), F = 5 static frames each.
Viewpoint poses are known (assumption A5). For every prefix k = 1..5 of the schedule the
sphere is estimated from the union of the views (§6.2–6.4, §6.7) and the four sufficiency
indicators of §6.5 are recorded (`cmlr.estimation.sufficiency`). The restoration is always
evaluated on the ghosts of VIEW 0 (the scan that has to be corrected), with the oracle
reflecting region of view 0, so that the strategies are compared on the same target set.

Three scene sets, kept apart (design §8.5):
    calibration  mirror 5 m ahead, yaw 15°, pitch -3°, height 0.5 m, seeds 100–129
    evaluation   E1/E2 scene (4 m, yaw 25°, pitch -5°, height 0.3 m), seeds 0–29
    holdout      mirror 3 m ahead, yaw 35°, pitch 0°, height 0.4 m, seeds 200–214
                 (added in the M4 review to test whether the calibrated rule transfers)
R ∈ {0.5, 1, 2, 4} m, surface-return models A/B.
Thresholds are chosen in analyse_e3.py on the calibration set only.

Run:  python experiments/e3_multiview/run_e3.py   (multiprocessing; ≈ 30 min)
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cmlr.correction import SphereModel, recover_observations  # noqa: E402
from cmlr.estimation import PipelineParams, estimate_sphere  # noqa: E402
from cmlr.estimation.sufficiency import assess  # noqa: E402
from cmlr.evaluation import recovery_metrics  # noqa: E402
from cmlr.preprocessing import Observations  # noqa: E402
from cmlr.scene.presets import e1_scene  # noqa: E402
from cmlr.scene.primitives import MirrorPart  # noqa: E402
from cmlr.sensor import OusterOS1, Pose  # noqa: E402
from cmlr.sim import ReturnModel, ReturnType, capture, orbit_poses, trace_views  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
VIEWS_DEG = (0.0, 20.0, -20.0, 30.0, -30.0)
FRAMES_PER_VIEW = 5
RADII = (0.5, 1.0, 2.0, 4.0)
MODELS = ("A", "B")
SCENES = {
    "calibration": dict(mirror_distance=5.0, yaw_deg=15.0, pitch_deg=-3.0, mirror_height=0.5),
    "evaluation": dict(mirror_distance=4.0, yaw_deg=25.0, pitch_deg=-5.0, mirror_height=0.3),
    "holdout": dict(mirror_distance=3.0, yaw_deg=35.0, pitch_deg=0.0, mirror_height=0.4),
}
SEEDS = {"calibration": list(range(100, 130)), "evaluation": list(range(0, 30)), "holdout": list(range(200, 215))}
PARAMS = PipelineParams()
SUCCESS = 0.05


def view_pose(apex: np.ndarray, phi_deg: float) -> Pose:
    """Sensor at the origin rotated by phi about the vertical axis through the mirror apex
    (one pose of :func:`cmlr.sim.orbit_poses`)."""
    return orbit_poses(apex, [phi_deg])[0]


@lru_cache(maxsize=None)
def setup(scene_tag: str, R: float):
    scene, mirror = e1_scene(radius=R, **SCENES[scene_tag])
    lidar = OusterOS1()
    mi = scene.objects.index(mirror)
    views = []
    for tr in trace_views(scene, orbit_poses(mirror.apex, VIEWS_DEG), lidar):
        region = ((np.asarray(tr.obj1) == mi) & (np.asarray(tr.part1) == MirrorPart.FRONT)).reshape(-1)
        views.append((tr, region))
    return scene, mirror, views


def one_run(task):
    scene_tag, R, model, seed = task
    scene, mirror, views = setup(scene_tag, R)
    rng = np.random.default_rng([seed, int(R * 10), MODELS.index(model), 3])
    session = capture(scene, orbit_poses(mirror.apex, VIEWS_DEG), FRAMES_PER_VIEW, ReturnModel(model), rng,
                      traces=[tr for tr, _ in views])
    frames, fview = session.frames, [int(v) for v in session.view_ids]
    # view-0 restoration target (fixed across prefixes)
    f0 = frames[:FRAMES_PER_VIEW]
    obs0 = Observations.from_frames(f0)
    gt0 = np.concatenate([f.gt_type.reshape(2, -1) for f in f0], axis=1)
    gp0 = np.concatenate([f.gt_point.reshape(2, -1, 3) for f in f0], axis=1)
    region0 = np.tile(views[0][1], FRAMES_PER_VIEW)
    ghost0 = gt0 == ReturnType.GHOST
    meas0 = obs0.S[None] + obs0.rho[..., None] * obs0.d[None]
    valid0 = np.isfinite(obs0.rho)

    def restore(C, Rr):
        r = recover_observations(obs0, SphereModel(C, Rr), region0, PARAMS.eps_r)
        m = recovery_metrics(meas0.reshape(-1, 3), r.point.reshape(-1, 3), gp0.reshape(-1, 3), r.cls.reshape(-1),
                             ghost0.reshape(-1), valid0.reshape(-1), r.held.reshape(-1), SUCCESS)
        return {k: m[k] for k in ("err_after_median", "err_after_p95", "S_recovery_percent", "RMSE_after",
                                  "RMSE_before", "hold_rate_percent", "n_true_ghost")}

    rec = {"scene": scene_tag, "R": R, "model": model, "seed": seed, "true": restore(mirror.center, mirror.radius),
           "prefix": []}
    for k in range(1, len(VIEWS_DEG) + 1):
        n_frames = k * FRAMES_PER_VIEW
        obs = Observations.from_frames(frames[:n_frames], views=fview[:n_frames])
        t0 = time.perf_counter()
        est = estimate_sphere(obs, PARAMS, np.random.default_rng([seed, k]))
        rep = assess(obs, est, PARAMS.eps_s, PARAMS.tau)
        p = {"k": k, "time_s": time.perf_counter() - t0, "indicators": rep.as_dict()}
        for e in ("odr", "ray"):
            f = est.fits.get(e) if est.ok else None
            p[f"E_R_{e}"] = abs(f.radius - R) / R * 100 if f else None
            p[f"E_C_{e}"] = float(np.linalg.norm(f.center - mirror.center)) if f else None
            p[e] = restore(f.center, f.radius) if f else None
        rec["prefix"].append(p)
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(s, R, m, seed) for s in SCENES for R in RADII for m in MODELS for seed in SEEDS[s]]
    t0 = time.time()
    runs = []
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for i, r in enumerate(pool.imap_unordered(one_run, tasks, chunksize=2)):
            runs.append(r)
            if (i + 1) % 40 == 0:
                print(f"{i + 1}/{len(tasks)} runs ({time.time() - t0:.0f} s)", flush=True)
    runs.sort(key=lambda r: (r["scene"], r["R"], r["model"], r["seed"]))
    meta = {"experiment": "E3", "python": platform.python_version(), "numpy": np.__version__,
            "views_deg": VIEWS_DEG, "frames_per_view": FRAMES_PER_VIEW, "scenes": SCENES, "seeds": SEEDS,
            "params": PARAMS.as_dict(), "success_radius_m": SUCCESS,
            "target": "ghosts of view 0, oracle reflecting region of view 0"}
    (OUT / "e3_runs.json").write_text(json.dumps({"meta": meta, "runs": runs}, default=float), encoding="utf-8")
    print(f"done: {len(runs)} runs in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
