"""E4-A — reflecting-region (rim) estimation (design §6.9, §6.13; milestone M5). Data generation.

Same scenes, viewpoints and random-stream layout as E3. For K = 1 (view 0 only) and K = 5
(all five views) the sphere is estimated (proposed ray-residual fit), the sufficiency
indicators are recorded, and the reflecting region is obtained in four ways:

    oracle   ground-truth cap beams of view 0 (upper bound, as in E2/E3)
    rim      proposed: rim-frame circle (cmlr.detection.rim), for several margins
    hull     naive: angular convex hull of the surface point set (the outermost mirror-surface
             returns taken as the rim — what the reference document warns against)
    whole    no region: the whole front of the estimated sphere

The view-0 ghosts are then restored with each region and scored. The margin is chosen in
analyse_region.py on the calibration set only.

Scene sets (frame width 3 cm unless noted):
    calibration      E3 calibration scene, seeds 100–129
    evaluation       E3 evaluation scene,  seeds 0–29
    holdout          E3 holdout scene,     seeds 200–214
    eval_fw1/fw6     evaluation scene with a 1 cm / 6 cm rim frame, seeds 0–14 (sensitivity)
    confirm          a fourth geometry never used before (mirror 6 m ahead, yaw 30°, pitch -8°,
                     height 0.6 m), seeds 300–314: the margin is fixed before this set is run

Run:  python experiments/e4_detection/run_region.py   (multiprocessing; ≈ 10 min)
      python experiments/e4_detection/run_region.py confirm   (only the confirmation set)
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
sys.path.insert(0, str(ROOT / "experiments" / "e3_multiview"))

import run_e3 as E3  # noqa: E402
from cmlr.correction import PointClass, SphereModel, recover_sphere  # noqa: E402
from cmlr.detection.rim import RegionParams, estimate_region  # noqa: E402
from cmlr.estimation import estimate_sphere  # noqa: E402
from cmlr.estimation.sphere_estimation import inside_angular_hull  # noqa: E402
from cmlr.estimation.sufficiency import assess  # noqa: E402
from cmlr.preprocessing import Observations  # noqa: E402
from cmlr.scene.presets import e1_scene  # noqa: E402
from cmlr.scene.primitives import MirrorPart  # noqa: E402
from cmlr.sensor import OusterOS1  # noqa: E402
from cmlr.sim import ReturnModel, ReturnType, capture, orbit_poses, trace_views  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
MARGINS = (-0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04)
SCENES = {
    "calibration": (E3.SCENES["calibration"], 0.03, list(range(100, 130))),
    "evaluation": (E3.SCENES["evaluation"], 0.03, list(range(0, 30))),
    "holdout": (E3.SCENES["holdout"], 0.03, list(range(200, 215))),
    "eval_fw1": (E3.SCENES["evaluation"], 0.01, list(range(0, 15))),
    "eval_fw6": (E3.SCENES["evaluation"], 0.06, list(range(0, 15))),
    "confirm": (dict(mirror_distance=6.0, yaw_deg=30.0, pitch_deg=-8.0, mirror_height=0.6), 0.03, list(range(300, 315))),
}
PARAMS = E3.PARAMS
REGION = RegionParams(margin=0.0)  # the margin is applied below for every value in MARGINS
SUCCESS = 0.05


@lru_cache(maxsize=2)  # traces of 5 views are large; unbounded caching exhausted RAM (M5)
def setup(tag: str, R: float):
    geom, fw, _ = SCENES[tag]
    scene, mirror = e1_scene(radius=R, frame_width=fw, **geom)
    lidar = OusterOS1()
    mi = scene.objects.index(mirror)
    views = []
    for tr in trace_views(scene, orbit_poses(mirror.apex, E3.VIEWS_DEG), lidar):
        region = ((np.asarray(tr.obj1) == mi) & (np.asarray(tr.part1) == MirrorPart.FRONT)).reshape(-1)
        views.append((tr, region))
    return scene, mirror, views


def score(obs0, cls, pts, held, gt, gp) -> dict:
    """Counts on view 0. A 'moved normal' is any non-ghost return classified GHOST."""
    valid = np.isfinite(obs0.rho)
    ghost = (gt == ReturnType.GHOST) & valid
    pred = (cls == PointClass.GHOST) & valid
    err = np.linalg.norm(pts - gp, axis=-1)
    e = err[ghost & pred]
    return {"n_ghost": int(ghost.sum()), "n_normal": int((valid & ~ghost).sum()),
            "TP": int((pred & ghost).sum()), "moved_normal": int((pred & ~ghost).sum()),
            "held_ghost": int((held & ghost).sum()),
            "within5": int(np.sum(e <= SUCCESS)),
            "err_median": float(np.median(e)) if e.size else None}


def restore(obs0, model: SphereModel, region_mask=None):
    cls, pts, held = [], [], []
    for k in range(2):
        r = recover_sphere(obs0.S, obs0.d, obs0.rho[k], model, PARAMS.eps_r, region_mask)
        cls.append(r.cls)
        pts.append(r.point)
        held.append(r.held)
    return np.array(cls), np.array(pts), np.array(held)


def one_run(task):
    tag, R, model, seed = task
    scene, mirror, views = setup(tag, R)
    rng = np.random.default_rng([seed, int(R * 10), E3.MODELS.index(model), 5])
    session = capture(scene, orbit_poses(mirror.apex, E3.VIEWS_DEG), E3.FRAMES_PER_VIEW, ReturnModel(model), rng,
                      traces=[tr for tr, _ in views])
    frames, fview = session.frames, [int(v) for v in session.view_ids]
    F = E3.FRAMES_PER_VIEW
    f0 = frames[:F]
    obs0 = Observations.from_frames(f0)
    gt = np.concatenate([f.gt_type.reshape(2, -1) for f in f0], axis=1)
    gp = np.concatenate([f.gt_point.reshape(2, -1, 3) for f in f0], axis=1)
    oracle = np.tile(views[0][1], F)
    rec = {"scene": tag, "R": R, "model": model, "seed": seed, "K": {}}
    for K in (1, 5):
        n = K * F
        obs = Observations.from_frames(frames[:n], views=fview[:n])
        est = estimate_sphere(obs, PARAMS, np.random.default_rng([seed, K, 7]))
        fit = est.fits.get("ray") if est.ok else None
        out = {"indicators": assess(obs, est, PARAMS.eps_s, PARAMS.tau).as_dict(), "sphere": fit is not None}
        if fit is None:
            rec["K"][K] = out
            continue
        C, Rr = fit.center, fit.radius
        out["E_R"] = abs(Rr - R) / R * 100
        out["E_C"] = float(np.linalg.norm(C - mirror.center))
        t0 = time.perf_counter()
        reg = estimate_region(obs, C, Rr, est.surface_beams, REGION, np.random.default_rng([seed, K, 11]))
        out["region_time_s"] = time.perf_counter() - t0
        out["region"] = reg.summary()
        if reg.center is not None:
            out["rim_radius_err"] = reg.radius - mirror.half_width
            out["rim_center_err"] = float(np.linalg.norm(reg.center - mirror.rim_center))
            out["rim_axis_err_deg"] = float(np.degrees(np.arccos(np.clip(
                (reg.center - C) / np.linalg.norm(reg.center - C) @ mirror.axis, -1, 1))))
        m = {}
        m["oracle"] = score(obs0, *restore(obs0, SphereModel(C, Rr), oracle), gt, gp)
        m["whole"] = score(obs0, *restore(obs0, SphereModel(C, Rr, assume_full_sphere=True)), gt, gp)
        G = obs.points(np.nanmin(np.where(np.isfinite(obs.rho), obs.rho, np.inf), axis=0))[est.surface_beams]
        from cmlr.correction import ray_sphere_front
        _, M, _ = ray_sphere_front(obs0.S, obs0.d, C, Rr)
        ok = np.isfinite(M).all(axis=1)
        hull = np.zeros(len(M), bool)
        hull[ok] = inside_angular_hull(G, M[ok], C, 0.0)
        m["hull"] = score(obs0, *restore(obs0, SphereModel(C, Rr), hull), gt, gp)
        for mg in MARGINS:
            if reg.ok and reg.radius - mg > 0:
                sm = SphereModel(C, Rr, reg.axis, float(np.arcsin(min(1.0, (reg.radius - mg) / Rr))))
            else:
                sm = SphereModel(C, Rr)  # region unconfirmed -> every beam on the sphere is held
            m[f"rim{mg * 100:+.0f}"] = score(obs0, *restore(obs0, sm), gt, gp)
        out["methods"] = m
        rec["K"][K] = out
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:]  # optional subset of scene sets
    tags = [t for t in SCENES if not only or t in only]
    tasks = [(t, R, m, s) for t in tags for R in E3.RADII for m in E3.MODELS for s in SCENES[t][2]]
    t0 = time.time()
    runs = []
    with Pool(min(16, max(1, (os.cpu_count() or 2) - 2)), maxtasksperchild=2) as pool:
        for i, r in enumerate(pool.imap_unordered(one_run, tasks, chunksize=15)):
            runs.append(r)
            if (i + 1) % 80 == 0:
                print(f"{i + 1}/{len(tasks)} runs ({time.time() - t0:.0f} s)", flush=True)
    runs.sort(key=lambda r: (r["scene"], r["R"], r["model"], r["seed"]))
    meta = {"experiment": "E4-A region", "python": platform.python_version(), "numpy": np.__version__,
            "scenes": {k: {"geometry": g, "frame_width": fw, "seeds": s} for k, (g, fw, s) in SCENES.items()},
            "margins_m": MARGINS, "region_params": REGION.as_dict(), "pipeline_params": PARAMS.as_dict(),
            "views_deg": E3.VIEWS_DEG, "frames_per_view": E3.FRAMES_PER_VIEW, "success_radius_m": SUCCESS,
            "target": "returns of view 0"}
    name = "region_runs.json" if not only else f"region_runs_{'_'.join(only)}.json"
    (OUT / name).write_text(json.dumps({"meta": meta, "runs": runs}, default=float), encoding="utf-8")
    print(f"done: {len(runs)} runs in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
