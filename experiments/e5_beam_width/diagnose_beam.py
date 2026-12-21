"""E5 (beam width) — cause decomposition of the L3 radius bias (post-hoc, uses ground truth).

For every run of `run_beam.py` the single-view estimate (k = 1, view 0, 5 frames) is rebuilt
with the identical random streams, and its surface set is broken down by
  * the ground truth of the selected return (mirror surface / direct / ghost), and
  * where the nominal beam centre lands (mirror front, rim frame, off the mirror).
The ray-residual sphere is then refitted on subsets of the same surface set:
  all          the estimate itself (as in run_beam.py)
  gt_surface   only returns whose dominant source is the mirror surface  (oracle)
  centre_front only beams whose centre ray hits the reflecting front       (oracle)
  pure         only returns with purity >= 0.9, i.e. not mixed pixels      (oracle, L3 only)
and each refit restores the view-0 ghosts (oracle region, as in E3).
All subsets use ground truth: this is a diagnosis of the cause, not a method.

Run:  python experiments/e5_beam_width/diagnose_beam.py [--workers 12] [--seeds 10]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "e3_multiview"))

import run_e3 as E3  # noqa: E402
from cmlr.correction import SphereModel, recover_observations  # noqa: E402
from cmlr.estimation import estimate_sphere  # noqa: E402
from cmlr.estimation.sphere_fit import fit_sphere_ray  # noqa: E402
from cmlr.evaluation import recovery_metrics  # noqa: E402
from cmlr.preprocessing import Observations  # noqa: E402
from cmlr.scene.presets import e1_scene  # noqa: E402
from cmlr.scene.primitives import MirrorPart  # noqa: E402
from cmlr.sensor import OusterOS1  # noqa: E402
from cmlr.sim import ReturnModel, ReturnType, compose_returns, trace  # noqa: E402
from cmlr.sim.beam import compose_footprint, trace_footprint  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SCENE = "evaluation"
SUBSETS = ("all", "gt_surface", "centre_front", "pure")


def one_run(task):
    R, model, seed, physics = task
    scene, mirror = e1_scene(radius=R, **E3.SCENES[SCENE])
    rng = np.random.default_rng([seed, int(R * 10), E3.MODELS.index(model), 3])  # = run_beam.py / run_e3.py
    lidar = OusterOS1()
    pose = E3.view_pose(mirror.apex, E3.VIEWS_DEG[0])
    F = E3.FRAMES_PER_VIEW
    if physics == "L3":  # view 0 is simulated first, so its frames are identical to run_beam.py
        ft = trace_footprint(scene, lidar, pose)
        tr = ft.center
        frames = [compose_footprint(scene, ft, ReturnModel(model), rng) for _ in range(F)]
        del ft
    else:
        tr = trace(scene, lidar.rays(pose))
        frames = [compose_returns(scene, tr, ReturnModel(model), rng) for _ in range(F)]
    mi = scene.objects.index(mirror)
    obj, part = np.asarray(tr.obj1).reshape(-1), np.asarray(tr.part1).reshape(-1)
    N = obj.size
    centre = np.where((obj == mi) & (part == MirrorPart.FRONT), 0, np.where((obj == mi) & (part == MirrorPart.FRAME), 1, 2))
    region0 = np.tile(centre == 0, F)

    obs = Observations.from_frames(frames)
    gt = np.concatenate([f.gt_type.reshape(2, -1) for f in frames], axis=1)
    gp = np.concatenate([f.gt_point.reshape(2, -1, 3) for f in frames], axis=1)
    pur = (np.concatenate([f.purity.reshape(2, -1) for f in frames], axis=1) if physics == "L3"
           else np.ones_like(obs.rho))
    ghost = gt == ReturnType.GHOST
    valid = np.isfinite(obs.rho)
    meas = obs.S[None] + obs.rho[..., None] * obs.d[None]

    def restore(C, Rr):
        r = recover_observations(obs, SphereModel(C, Rr), region0, E3.PARAMS.eps_r)
        m = recovery_metrics(meas.reshape(-1, 3), r.point.reshape(-1, 3), gp.reshape(-1, 3), r.cls.reshape(-1),
                             ghost.reshape(-1), valid.reshape(-1), r.held.reshape(-1), E3.SUCCESS)
        return m["err_after_median"], m["S_recovery_percent"]

    est = estimate_sphere(obs, E3.PARAMS, np.random.default_rng([seed, 1]))  # = run_e3.py, k = 1
    rec = {"physics": physics, "R": R, "model": model, "seed": seed}
    fit0 = est.fits.get("ray") if est.ok else None
    if fit0 is None:
        rec["ok"] = False
        return rec
    b, rho = est.surface_beams, est.surface_rho
    rr = np.where(np.isfinite(obs.rho[:, b]), obs.rho[:, b], np.inf)
    slot = np.argmin(np.abs(rr - rho[None]), axis=0)
    t = gt[slot, b]
    p = pur[slot, b]
    c = centre[b % N]
    X = obs.S[b] + rho[:, None] * obs.d[b]
    dist = np.linalg.norm(X - mirror.center, axis=1) - mirror.radius
    surf = t == ReturnType.MIRROR_SURFACE
    rec["ok"] = True
    rec["n"] = int(b.size)
    rec["composition"] = {
        "gt_surface": float(surf.mean()), "gt_direct": float((t == ReturnType.DIRECT).mean()),
        "gt_ghost": float((t == ReturnType.GHOST).mean()),
        "centre_front": float((c == 0).mean()), "centre_frame": float((c == 1).mean()),
        "centre_off": float((c == 2).mean()), "mixed": float((p < 0.9).mean()),
        "direct_on_frame_beam": float(((t == ReturnType.DIRECT) & (c == 1)).mean()),
        "direct_dist_median_cm": float(np.median(dist[t == ReturnType.DIRECT]) * 100) if (t == ReturnType.DIRECT).any() else None,
        "surface_dist_median_cm": float(np.median(dist[surf]) * 100) if surf.any() else None}
    masks = {"all": np.ones(b.size, bool), "gt_surface": surf, "centre_front": c == 0, "pure": p >= 0.9}
    rec["fits"] = {}
    for name in SUBSETS:
        m = masks[name]
        if m.sum() < 10:
            rec["fits"][name] = None
            continue
        if name == "all":
            f = fit0
        else:
            try:
                f = fit_sphere_ray(obs.S[b[m]], obs.d[b[m]], rho[m], (fit0.center, fit0.radius))
            except (ValueError, np.linalg.LinAlgError):
                rec["fits"][name] = None
                continue
        e, s = restore(f.center, f.radius)
        rec["fits"][name] = {"n": int(m.sum()), "E_R": abs(f.radius - R) / R * 100, "R_hat": float(f.radius),
                             "E_C_cm": float(np.linalg.norm(f.center - mirror.center) * 100),
                             "err_median_cm": e * 100, "recall_percent": s}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    tasks = [(R, m, s, ph) for ph in ("L3", "L2") for R in (4.0, 2.0, 1.0, 0.5) for m in E3.MODELS
             for s in range(args.seeds)]
    t0 = time.time()
    with Pool(args.workers, maxtasksperchild=4) as pool:
        runs = pool.map(one_run, tasks, chunksize=1)
    runs.sort(key=lambda r: (r["physics"], r["R"], r["model"], r["seed"]))
    out = OUT / "beam_diagnosis.json"
    out.write_text(json.dumps({"subsets": SUBSETS, "runs": runs}, indent=1), encoding="utf-8")
    print(f"wrote {out} ({len(runs)} runs) in {time.time() - t0:.0f} s\n")

    def med(v):
        v = [x for x in v if x is not None]
        return np.median(v) if v else float("nan")

    print("phys model R  | n_ok | surface set: gt_surf  centre_front/frame/off  mixed  direct d[cm] | "
          "E_R % (all / gt_surf / centre_front / pure) | err cm (all / gt_surf / centre_front / pure)")
    for ph in ("L2", "L3"):
        for model in E3.MODELS:
            for R in (0.5, 1.0, 2.0, 4.0):
                sel = [r for r in runs if r["physics"] == ph and r["model"] == model and r["R"] == R and r["ok"]]
                if not sel:
                    print(f"{ph} {model} {R:>3} | 0")
                    continue
                cm = lambda k: med([r["composition"][k] for r in sel])  # noqa: E731
                er = [med([r["fits"][s]["E_R"] for r in sel if r["fits"][s]]) for s in SUBSETS]
                ee = [med([r["fits"][s]["err_median_cm"] for r in sel if r["fits"][s]]) for s in SUBSETS]
                print(f"{ph} {model} {R:>3} | {len(sel):>4} | {cm('gt_surface'):.3f}  {cm('centre_front'):.2f}/{cm('centre_frame'):.2f}/"
                      f"{cm('centre_off'):.2f}  {cm('mixed'):.3f}  {cm('direct_dist_median_cm'):.1f} | "
                      + " / ".join(f"{x:.2f}" for x in er) + " | " + " / ".join(f"{x:.2f}" for x in ee))


if __name__ == "__main__":
    main()
