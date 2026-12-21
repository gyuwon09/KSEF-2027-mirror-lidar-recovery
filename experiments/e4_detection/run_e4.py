"""E4-B — control scenes, end-to-end (design §8 E4, §6.8, §6.13; milestone M5). Data generation.

The mirror of the E3 scenes is replaced by a control object at the same place
(cmlr.scene.presets.e4_scene): no object, opaque ball, foliage, flat glass pane, transparent
convex cap with the mirror's geometry and rim frame (hard negative), and the mirror itself
(positive control). Every run goes through the full decision chain of cmlr.pipeline:
conditional views (0°, +20°, -20°, +30°, -30°, F = 5 frames each) -> sufficiency rule (E3)
-> rim (margin from E4-A, calibration set) -> discrimination (ratio > 1, no tuning)
-> restoration of view 0.

Scene sets as in E3/E4-A: calibration (seeds 100–114), evaluation (0–14), holdout (200–214),
and the fourth geometry of E4-A (confirm, seeds 300–314), added with the curvature test.
R ∈ {0.5, 1, 2, 4} m for the mirror and the glass cap; models A/B for every object.

Run:  python experiments/e4_detection/run_e4.py   (multiprocessing; ≈ 15 min)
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
from cmlr.correction import PointClass  # noqa: E402
from cmlr.detection.rim import RegionParams  # noqa: E402
from cmlr.estimation.sufficiency import SufficiencyThresholds  # noqa: E402
from cmlr.pipeline import SystemParams, process  # noqa: E402
from cmlr.scene.presets import e4_scene  # noqa: E402
from cmlr.sensor import OusterOS1  # noqa: E402
from cmlr.sim import ReturnModel, ReturnType, capture, orbit_poses, trace_views  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SEEDS = {"calibration": list(range(100, 115)), "evaluation": list(range(0, 15)), "holdout": list(range(200, 215)),
         "confirm": list(range(300, 315))}
GEOM = dict(E3.SCENES, confirm=dict(mirror_distance=6.0, yaw_deg=30.0, pitch_deg=-8.0, mirror_height=0.6))
KINDS_R = ("mirror", "glass_cap")  # radius matters
KINDS_FIXED = ("foliage", "glass_pane", "none", "ball")
SUCCESS = 0.05


def system_params() -> SystemParams:
    rule = json.loads((ROOT / "experiments/e3_multiview/results/e3_summary.json").read_text(encoding="utf-8"))["adopted_rule"]
    margin = json.loads((OUT / "region_summary.json").read_text(encoding="utf-8"))["adopted_margin_m"]
    return SystemParams(rule=SufficiencyThresholds(**rule), region=RegionParams(margin=margin))


@lru_cache(maxsize=2)  # traces of 5 views are large; unbounded caching exhausted RAM (M5)
def setup(tag: str, kind: str, R: float, seed_obj: int):
    geom = GEOM[tag]
    scene, _ = e4_scene(kind, radius=R, seed=seed_obj, **geom)
    apex = np.array([geom["mirror_distance"], 0.0, geom["mirror_height"]])
    poses = orbit_poses(apex, E3.VIEWS_DEG)
    return scene, poses, trace_views(scene, poses, OusterOS1())


def one_run(task):
    tag, kind, R, model, seed, params = task
    scene, poses, trs = setup(tag, kind, R, seed if kind == "foliage" else 0)
    rng = np.random.default_rng([seed, int(R * 10), "AB".index(model), 13])
    fbv = capture(scene, poses, E3.FRAMES_PER_VIEW, ReturnModel(model), rng, traces=trs).frames_by_view
    t0 = time.perf_counter()
    res = process(fbv, params, seed)
    dt = time.perf_counter() - t0
    gt = np.concatenate([f.gt_type.reshape(2, -1) for f in fbv[0]], axis=1)
    gp = np.concatenate([f.gt_point.reshape(2, -1, 3) for f in fbv[0]], axis=1)
    valid = np.isfinite(res.point[..., 0])
    ghost = (gt == ReturnType.GHOST) & valid
    pred = (res.cls == PointClass.GHOST) & valid
    err = np.linalg.norm(res.point - gp, axis=-1)[pred & ghost]
    out = {"scene": tag, "kind": kind, "R": R, "model": model, "seed": seed, "status": res.status,
           "k_used": res.k_used, "time_s": dt,
           "n_ghost": int(ghost.sum()), "n_normal": int((valid & ~ghost).sum()),
           "TP": int((pred & ghost).sum()), "moved_normal": int((pred & ~ghost).sum()),
           "held": int((res.held & valid).sum()), "held_ghost": int((res.held & ghost).sum()),
           "within5": int(np.sum(err <= SUCCESS)), "err_median": float(np.median(err)) if err.size else None,
           "indicators": res.indicators,
           "region": res.region.summary() if res.region is not None else None,
           "disc": res.disc.as_dict() if res.disc is not None else None}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    params = system_params()
    tasks = []
    # ordered so that one chunk of 15 seeds shares a scene (cache hits in the worker)
    for tag, seeds in SEEDS.items():
        for k, radii in [(k, E3.RADII) for k in KINDS_R] + [(k, (1.0,)) for k in KINDS_FIXED]:
            for R in radii:
                for m in ("A", "B"):
                    tasks += [(tag, k, R, m, s, params) for s in seeds]
    t0 = time.time()
    runs = []
    with Pool(min(16, max(1, (os.cpu_count() or 2) - 2)), maxtasksperchild=2) as pool:
        for i, r in enumerate(pool.imap_unordered(one_run, tasks, chunksize=15)):
            runs.append(r)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(tasks)} runs ({time.time() - t0:.0f} s)", flush=True)
    runs.sort(key=lambda r: (r["scene"], r["kind"], r["R"], r["model"], r["seed"]))
    meta = {"experiment": "E4-B controls", "python": platform.python_version(), "numpy": np.__version__,
            "scenes": GEOM, "seeds": SEEDS, "system_params": params.as_dict(),
            "views_deg": E3.VIEWS_DEG, "frames_per_view": E3.FRAMES_PER_VIEW, "success_radius_m": SUCCESS,
            "target": "returns of view 0"}
    (OUT / "e4_runs.json").write_text(json.dumps({"meta": meta, "runs": runs}, default=float), encoding="utf-8")
    print(f"done: {len(runs)} runs in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
