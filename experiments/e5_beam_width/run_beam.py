"""E5 (beam width) — effect of the finite beam footprint (L3) on the method. Data generation.

Paired design: the same scenes, seeds and processing, simulated once with thin beams (L2,
the model of E0–E4) and once with the beam footprint (L3, `cmlr.sim.beam`: 24 sub-rays,
9.5 mm exit diameter, 0.18° divergence FWHM, echoes merged into waveform peaks).

Scene: E3 evaluation geometry (mirror 4 m, yaw 25°, pitch -5°, three target objects),
R ∈ {0.5, 1, 2, 4} m, surface-return models A/B, seeds 0–9, views 0°, +20°, -20°, +30°,
-30° with 5 frames each. With L2 the random streams are those of `run_e3.py`, so the L2 half
reproduces E3 (checked by `analyse_beam.py`).

Per run:
  * E3 part (oracle reflecting region, as in E3): for k = 1..5 views, the proposed sphere
    estimate, its errors, the sufficiency indicators and rule, the restoration of the view-0
    ghosts, and the composition of the surface set by ground truth (mirror surface or not).
    Restoration with the true sphere is the upper bound.
  * E4 part: the full decision chain (`cmlr.pipeline.process`: rule, curvature test, rim,
    discrimination) on the same frames, with the E3 rule and the E4-A margin.

Ground truth under L3 is that of each peak's dominant source (`FootprintFrame`).

Run:  python experiments/e5_beam_width/run_beam.py [--workers 12] [--seeds 10]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from multiprocessing import Pool
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "e3_multiview"))
sys.path.insert(0, str(ROOT / "experiments" / "e4_detection"))

import run_e3 as E3  # noqa: E402
import run_e4 as E4  # noqa: E402
from cmlr.correction import PointClass, SphereModel, recover_observations  # noqa: E402
from cmlr.estimation import estimate_sphere  # noqa: E402
from cmlr.estimation.sufficiency import assess  # noqa: E402
from cmlr.evaluation import recovery_metrics  # noqa: E402
from cmlr.pipeline import process  # noqa: E402
from cmlr.preprocessing import Observations  # noqa: E402
from cmlr.scene.presets import e1_scene  # noqa: E402
from cmlr.scene.primitives import MirrorPart  # noqa: E402
from cmlr.sensor import OusterOS1  # noqa: E402
from cmlr.sim import ReturnModel, ReturnType, capture, orbit_poses  # noqa: E402
from cmlr.sim.beam import BeamFootprint  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

# 테두리 빔 필터(E5 §6): 환경변수 CMLR_EDGE_FILTER=1 이면 켜고, CMLR_EDGE_SCALE 로 발자국 배율을 정한다.
# 모듈 최상위에서 정하므로 작업 프로세스(spawn)에도 같게 적용된다. 기본은 꺼짐(E5 본 실험과 같음).
EDGE_FILTER = os.environ.get("CMLR_EDGE_FILTER", "0") == "1"
EDGE_SCALE = float(os.environ.get("CMLR_EDGE_SCALE", "1.0"))
if EDGE_FILTER:
    E3.PARAMS = replace(E3.PARAMS, edge_filter=True, edge_footprint_scale=EDGE_SCALE)
SCENE = "evaluation"
PHYSICS = ("L2", "L3")


def passes(ind: dict, rule) -> bool:
    def f(v):
        return v is not None and np.isfinite(v)
    return ((rule.n_min is None or ind["n_distinct"] >= rule.n_min)
            and (rule.e_pred_max is None or (f(ind["e_pred"]) and ind["e_pred"] <= rule.e_pred_max))
            and (rule.z_min is None or (f(ind["z_curv"]) and ind["z_curv"] >= rule.z_min))
            and (rule.kappa_max is None or (f(ind["kappa"]) and ind["kappa"] <= rule.kappa_max)))


def simulate(scene, mirror, model: str, physics: str, rng):
    """Frames of the 5 views (view by view, so only one view's sub-ray traces are in memory),
    their view index, the ground-truth region of view 0 and the frame-hit mask of view 0."""
    mi = scene.objects.index(mirror)
    session = capture(scene, orbit_poses(mirror.apex, E3.VIEWS_DEG), E3.FRAMES_PER_VIEW, ReturnModel(model), rng,
                      physics=physics, lidar=OusterOS1())
    region0, frame0 = session.region(0, mi, MirrorPart.FRONT), session.region(0, mi, MirrorPart.FRAME)
    return session.frames, [int(v) for v in session.view_ids], region0, frame0


def surface_composition(obs, est, frames, mirror) -> dict:
    """Ground truth of the returns that make up the surface set of a sphere estimate."""
    b, rho = est.surface_beams, est.surface_rho
    gt = np.concatenate([f.gt_type.reshape(2, -1) for f in frames], axis=1)[:, b]
    slot = np.nanargmin(np.abs(np.where(np.isfinite(obs.rho[:, b]), obs.rho[:, b], np.inf) - rho[None]), axis=0)
    t = gt[slot, np.arange(len(b))]
    X = obs.S[b] + rho[:, None] * obs.d[b]
    dist = np.linalg.norm(X - mirror.center, axis=1) - mirror.radius
    surf = t == ReturnType.MIRROR_SURFACE
    return {"n": int(len(b)), "frac_surface": float(surf.mean()),
            "frac_direct": float((t == ReturnType.DIRECT).mean()),
            "dist_median_nonsurface": float(np.median(dist[~surf])) if (~surf).any() else None,
            "dist_p95_abs": float(np.percentile(np.abs(dist), 95))}


def one_run(task):
    R, model, seed, physics, sys_params = task
    t_start = time.perf_counter()
    scene, mirror = e1_scene(radius=R, **E3.SCENES[SCENE])
    rng = np.random.default_rng([seed, int(R * 10), E3.MODELS.index(model), 3])  # = run_e3.py
    frames, fview, region, frame_mask = simulate(scene, mirror, model, physics, rng)
    F = E3.FRAMES_PER_VIEW

    # ---------- E3 part: oracle region, k = 1..5 --------------------------------------------
    f0 = frames[:F]
    obs0 = Observations.from_frames(f0)
    gt0 = np.concatenate([f.gt_type.reshape(2, -1) for f in f0], axis=1)
    gp0 = np.concatenate([f.gt_point.reshape(2, -1, 3) for f in f0], axis=1)
    region0 = np.tile(region, F)
    ghost0 = gt0 == ReturnType.GHOST
    meas0 = obs0.S[None] + obs0.rho[..., None] * obs0.d[None]
    valid0 = np.isfinite(obs0.rho)
    pur = getattr(f0[0], "purity", None)
    mixed0 = (np.concatenate([f.purity.reshape(2, -1) for f in f0], axis=1) < 0.9) & valid0 if pur is not None else None

    def restore(C, Rr):
        r = recover_observations(obs0, SphereModel(C, Rr), region0, E3.PARAMS.eps_r)
        m = recovery_metrics(meas0.reshape(-1, 3), r.point.reshape(-1, 3), gp0.reshape(-1, 3), r.cls.reshape(-1),
                             ghost0.reshape(-1), valid0.reshape(-1), r.held.reshape(-1), E3.SUCCESS)
        out = {k: m[k] for k in ("err_after_median", "err_after_p95", "S_recovery_percent", "RMSE_after",
                                 "n_true_ghost")}
        out["moved_normal"] = int(((r.cls == PointClass.GHOST) & valid0 & ~ghost0).sum())
        return out

    rec = {"physics": physics, "scene": SCENE, "R": R, "model": model, "seed": seed,
           "true": restore(mirror.center, mirror.radius),
           "n_frame_beams_view0": int(frame_mask.sum()),
           "view0": {"n_valid": int(valid0.sum()), "n_ghost": int(ghost0.sum()),
                     "n_dual_beams": int(valid0.all(axis=0).sum()),
                     "n_mixed": int(mixed0.sum()) if mixed0 is not None else 0},
           "prefix": []}
    for k in range(1, len(E3.VIEWS_DEG) + 1):
        obs = Observations.from_frames(frames[:k * F], views=fview[:k * F])
        est = estimate_sphere(obs, E3.PARAMS, np.random.default_rng([seed, k]))  # = run_e3.py
        rep = assess(obs, est, E3.PARAMS.eps_s, E3.PARAMS.tau).as_dict()
        fit = est.fits.get("ray") if est.ok else None
        p = {"k": k, "indicators": rep, "passes": bool(fit is not None and passes(rep, sys_params.rule)),
             "E_R": abs(fit.radius - R) / R * 100 if fit else None,
             "R_hat": float(fit.radius) if fit else None,
             "n_candidates": est.n_candidates, "n_edge_removed": est.n_edge_removed,
             "E_C": float(np.linalg.norm(fit.center - mirror.center)) if fit else None,
             "ray": restore(fit.center, fit.radius) if fit else None,
             "surface": surface_composition(obs, est, frames[:k * F], mirror) if fit else None}
        rec["prefix"].append(p)

    # ---------- E4 part: full decision chain on the same frames -------------------------------
    fbv = [frames[v * F:(v + 1) * F] for v in range(len(E3.VIEWS_DEG))]
    res = process(fbv, sys_params, seed)
    valid = np.isfinite(res.point[..., 0])
    ghost = (gt0 == ReturnType.GHOST) & valid
    pred = (res.cls == PointClass.GHOST) & valid
    err = np.linalg.norm(res.point - gp0, axis=-1)[pred & ghost]
    rec["system"] = {"status": res.status, "k_used": res.k_used, "R_hat": float(res.sphere[1]) if res.sphere else None,
                     "n_ghost": int(ghost.sum()), "n_normal": int((valid & ~ghost).sum()),
                     "TP": int((pred & ghost).sum()), "moved_normal": int((pred & ~ghost).sum()),
                     "held": int((res.held & valid).sum()), "held_ghost": int((res.held & ghost).sum()),
                     "within5": int(np.sum(err <= E3.SUCCESS)),
                     "err_median": float(np.median(err)) if err.size else None,
                     "rim": res.region.summary() if res.region is not None else None,
                     "disc_ratio": float(res.disc.ratio) if res.disc is not None and res.disc.decided else None}
    rec["time_s"] = time.perf_counter() - t_start
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--radii", type=float, nargs="*", default=list(E3.RADII))
    ap.add_argument("--models", nargs="*", default=list(E3.MODELS))
    ap.add_argument("--out", default=str(OUT / "beam_runs.json"))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sp = replace(E4.system_params(), pipeline=E3.PARAMS)
    # L3 tasks first (slow), largest radii first within them
    tasks = [(R, m, s, ph, sp) for ph in ("L3", "L2") for R in sorted(args.radii, reverse=True)
             for m in args.models for s in range(args.seeds)]
    t0 = time.time()
    runs = []
    with Pool(min(args.workers, len(tasks)), maxtasksperchild=2) as pool:
        for i, r in enumerate(pool.imap_unordered(one_run, tasks, chunksize=1)):
            runs.append(r)
            if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                print(f"{i + 1}/{len(tasks)} runs, {time.time() - t0:.0f} s", flush=True)
    runs.sort(key=lambda r: (r["physics"], r["R"], r["model"], r["seed"]))
    meta = {"generated": time.strftime("%Y-%m-%d %H:%M"), "python": platform.python_version(),
            "numpy": np.__version__, "scene": SCENE, "geometry": E3.SCENES[SCENE], "seeds": list(range(args.seeds)),
            "radii": args.radii, "models": args.models, "views_deg": list(E3.VIEWS_DEG),
            "frames_per_view": E3.FRAMES_PER_VIEW, "footprint": BeamFootprint().as_dict(),
            "edge_filter": EDGE_FILTER, "edge_footprint_scale": EDGE_SCALE,
            "rule": sp.rule.__dict__, "region_margin_m": sp.region.margin, "z_curved": sp.z_curved,
            "eps_r": E3.PARAMS.eps_r, "success_radius": E3.SUCCESS, "wall_time_s": time.time() - t0}
    Path(args.out).write_text(json.dumps({"meta": meta, "runs": runs}, indent=1), encoding="utf-8")
    print(f"wrote {args.out} ({len(runs)} runs) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
