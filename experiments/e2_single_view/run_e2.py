"""E2 — single view, UNKNOWN sphere (design §8.1, RQ1–RQ3).

The algorithm receives only the sensor output (beam origins and directions, up to two
ranges per beam stored strongest-first, signal) and estimates the mirror sphere itself
(§6.2–6.4, §6.7). The reflecting region is given as an ORACLE (beams that hit the front
surface of the mirror), because rim/region estimation (§6.9) belongs to milestone M5 and
detection is evaluated separately from the restoration mathematics (design §8.1).

Factors   R ∈ {0.5, 1, 2, 4} m (half aperture w = 0.425 m, apex 4 m from the sensor),
          surface-return model A (only near-normal incidence ≤ 10°) / B (diffuse ρ_m = 0.02),
          F ∈ {1, 10} static frames.  30 seeds each.
Methods   B0 no correction | B2 plane fit (Shadow Boxing type) | linear sphere |
          B3 orthogonal-distance sphere (reference document) | proposed ray-residual sphere |
          upper bound: true sphere.  All with the same oracle region and ε_r.
Thresholds are fixed a priori from the sensor model (PipelineParams); nothing is tuned
on these runs, so there is no separate calibration split in E2.

Run:  python experiments/e2_single_view/run_e2.py      (≈ 10 min)
Outputs: experiments/e2_single_view/results/e2_runs.json, e2_summary.json
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cmlr  # noqa: E402
from cmlr.correction import (  # noqa: E402
    SphereModel, fit_plane, recover_observations, recover_observations_plane)
from cmlr.estimation import PipelineParams, estimate_sphere  # noqa: E402
from cmlr.evaluation import recovery_metrics  # noqa: E402
from cmlr.preprocessing import Observations, split_returns  # noqa: E402
from cmlr.scene.presets import e1_scene  # noqa: E402
from cmlr.scene.primitives import MirrorPart  # noqa: E402
from cmlr.sensor import OusterOS1  # noqa: E402
from cmlr.sim import ReturnModel, ReturnType, compose_returns, trace  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
RADII = (0.5, 1.0, 2.0, 4.0)
MODELS = ("A", "B")
FRAMES = (1, 10)
SEEDS = list(range(30))
SUCCESS = 0.05
ESTIMATORS = ("linear", "odr", "ray")
METHODS = ("plane", "linear", "odr", "ray", "true")
PARAMS = PipelineParams()


def one_run(scene, mirror, tr, region_px, model_name, F, seed, r_idx):
    rng = np.random.default_rng([seed, r_idx, MODELS.index(model_name), F])
    frames = [compose_returns(scene, tr, ReturnModel(model_name), rng) for _ in range(F)]
    obs = Observations.from_frames(frames)
    gt_type = np.concatenate([f.gt_type.reshape(2, -1) for f in frames], axis=1)
    gt_point = np.concatenate([f.gt_point.reshape(2, -1, 3) for f in frames], axis=1)
    region = np.tile(region_px, F)
    rec = {"seed": seed, "R": mirror.radius, "model": model_name, "F": F}

    # ---- RQ1: near/far split and surface point set ------------------------------------
    sp = split_returns(obs, PARAMS.tau)
    surf = gt_type == ReturnType.MIRROR_SURFACE
    ghost = gt_type == ReturnType.GHOST
    possible = surf.any(axis=0) & ghost.any(axis=0)  # beams where a correct dual exists
    near_slot = np.argmin(np.where(np.isfinite(obs.rho), obs.rho, np.inf), axis=0)
    far_slot = 1 - near_slot
    idx = np.arange(obs.rho.shape[1])
    correct = sp.dual & surf[near_slot, idx] & ghost[far_slot, idx]
    rec["n_dual_candidates"] = int(sp.dual.sum())
    rec["candidate_precision"] = float(correct.sum() / max(sp.dual.sum(), 1))
    rec["candidate_recall"] = float(correct.sum() / max(possible.sum(), 1))
    rec["n_true_surface_returns"] = int(surf.sum())
    rec["n_true_ghost_returns"] = int(ghost.sum())

    t0 = time.perf_counter()
    est = estimate_sphere(obs, PARAMS, np.random.default_rng(seed))
    rec["time_estimate_s"] = time.perf_counter() - t0
    rec["estimate_ok"] = est.ok  # an estimator RETURNED a sphere; says nothing about its accuracy
    rec["reason"] = est.reason
    rec["n_surface_set"] = int(est.surface_beams.size) if est.surface_beams is not None else 0
    rec["n_augmented"] = est.n_augmented
    if est.surface_beams is not None and est.surface_beams.size:
        k = np.array([np.flatnonzero(np.isclose(obs.rho[:, b], r))[0]
                      for b, r in zip(est.surface_beams, est.surface_rho)])
        rec["surface_set_purity"] = float(np.mean(surf[k, est.surface_beams]))
    else:
        rec["surface_set_purity"] = float("nan")

    # ---- RQ2: sphere parameters -----------------------------------------------------------
    for e in ESTIMATORS:
        f = est.fits.get(e) if est.ok else None
        rec[f"E_R_{e}"] = abs(f.radius - mirror.radius) / mirror.radius * 100 if f else float("nan")
        rec[f"E_C_{e}"] = float(np.linalg.norm(f.center - mirror.center)) if f else float("nan")

    # ---- RQ3: restoration ---------------------------------------------------------------------
    measured = obs.S[None] + obs.rho[..., None] * obs.d[None]
    valid = np.isfinite(obs.rho)
    sensor = obs.S.mean(axis=0)
    for m in METHODS:
        if m == "true":
            r = recover_observations(obs, SphereModel(mirror.center, mirror.radius), region, PARAMS.eps_r)
        elif m == "plane":
            if not est.ok:
                r = None
            else:
                G = obs.S[est.surface_beams] + est.surface_rho[:, None] * obs.d[est.surface_beams]
                q, n = fit_plane(G, sensor)
                r = recover_observations_plane(obs, q, n, region, PARAMS.eps_r)
        else:
            f = est.fits.get(m) if est.ok else None
            r = recover_observations(obs, SphereModel(f.center, f.radius), region, PARAMS.eps_r) if f else None
        if r is None:
            rec[f"{m}"] = None
            continue
        met = recovery_metrics(measured.reshape(-1, 3), r.point.reshape(-1, 3), gt_point.reshape(-1, 3),
                               r.cls.reshape(-1), ghost.reshape(-1), valid.reshape(-1), r.held.reshape(-1),
                               SUCCESS)
        rec[m] = {k: met[k] for k in ("precision", "recall", "RMSE_before", "RMSE_after", "eta_percent",
                                      "err_after_median", "err_after_p95", "S_recovery_percent",
                                      "hold_rate_percent", "normal_moved_percent", "n_true_ghost")}
    return rec


def med(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not v.size:
        return {"median": None, "q25": None, "q75": None, "n": 0}
    return {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
            "q75": float(np.percentile(v, 75)), "n": int(v.size)}


def summarise(runs):
    out = []
    for R in RADII:
        for model in MODELS:
            for F in FRAMES:
                rs = [r for r in runs if r["R"] == R and r["model"] == model and r["F"] == F]
                s = {"R": R, "model": model, "F": F, "n_runs": len(rs),
                     "estimate_ok_rate": float(np.mean([r["estimate_ok"] for r in rs])),
                     "n_dual_candidates": med([r["n_dual_candidates"] for r in rs]),
                     "candidate_precision": med([r["candidate_precision"] for r in rs]),
                     "candidate_recall": med([r["candidate_recall"] for r in rs]),
                     "n_surface_set": med([r["n_surface_set"] for r in rs]),
                     "surface_set_purity": med([r["surface_set_purity"] for r in rs]),
                     "time_estimate_s": med([r["time_estimate_s"] for r in rs])}
                for e in ESTIMATORS:
                    s[f"E_R_{e}"] = med([r[f"E_R_{e}"] for r in rs])
                    s[f"E_C_{e}_cm"] = med([r[f"E_C_{e}"] * 100 for r in rs])
                    s[f"E_R_{e}_below5pct_rate"] = float(np.mean([np.isfinite(r[f"E_R_{e}"]) and r[f"E_R_{e}"] < 5
                                                                  for r in rs]))
                s["RMSE_before"] = med([r["true"]["RMSE_before"] for r in rs])
                for m in METHODS:
                    ok = [r[m] for r in rs if r[m] is not None]
                    s[m] = {k: med([o[k] for o in ok]) for k in ("RMSE_after", "err_after_median", "err_after_p95",
                                                               "S_recovery_percent", "precision", "recall",
                                                               "hold_rate_percent", "normal_moved_percent")}
                    s[m]["available_runs"] = len(ok)
                # paired test: proposed (ray) vs reference-document estimator (odr), per-seed median error
                pairs = [(r["ray"]["err_after_median"], r["odr"]["err_after_median"]) for r in rs
                         if r["ray"] is not None and r["odr"] is not None]
                if len(pairs) >= 10:
                    a, b = np.array(pairs).T
                    st = wilcoxon(a, b)
                    s["wilcoxon_ray_vs_odr"] = {"n": len(pairs), "statistic": float(st.statistic),
                                               "p_value": float(st.pvalue),
                                               "ray_better_fraction": float(np.mean(a < b))}
                out.append(s)
    holm(out)
    return out


def holm(cells):
    """Holm–Bonferroni over the ray-vs-odr Wilcoxon tests, separately per surface-return model."""
    for model in MODELS:
        tests = sorted([c for c in cells if c["model"] == model and "wilcoxon_ray_vs_odr" in c
                        and np.isfinite(c["wilcoxon_ray_vs_odr"]["p_value"])],
                       key=lambda c: c["wilcoxon_ray_vs_odr"]["p_value"])
        running = 0.0
        for i, c in enumerate(tests):
            w = c["wilcoxon_ray_vs_odr"]
            running = max(running, min(1.0, (len(tests) - i) * w["p_value"]))
            w["p_holm"] = running
            w["n_tests_in_family"] = len(tests)


def main():
    if "--summarise-only" in sys.argv:  # recompute the summary from the stored runs
        data = json.loads((OUT / "e2_runs.json").read_text(encoding="utf-8"))
        (OUT / "e2_summary.json").write_text(json.dumps({"meta": data["meta"], "summary": summarise(data["runs"])},
                                                        indent=1), encoding="utf-8")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    lidar = OusterOS1()
    runs = []
    t_start = time.time()
    for r_idx, R in enumerate(RADII):
        scene, mirror = e1_scene(radius=R)
        tr = trace(scene, lidar.rays())
        mi = scene.objects.index(mirror)
        region_px = ((np.asarray(tr.obj1) == mi) & (np.asarray(tr.part1) == MirrorPart.FRONT)).reshape(-1)
        print(f"R = {R} m: {int(region_px.sum())} beams hit the mirror front", flush=True)
        for model in MODELS:
            for F in FRAMES:
                for seed in SEEDS:
                    runs.append(one_run(scene, mirror, tr, region_px, model, F, seed, r_idx))
                print(f"  model {model} F={F:2d} done ({time.time() - t_start:.0f} s)", flush=True)
    summary = summarise(runs)
    meta = {"experiment": "E2", "cmlr_version": getattr(cmlr, "__version__", "dev"),
            "python": platform.python_version(), "numpy": np.__version__,
            "params": PARAMS.as_dict(), "seeds": SEEDS, "success_radius_m": SUCCESS,
            "region": "oracle: beams whose first hit is the mirror front surface"}
    (OUT / "e2_runs.json").write_text(json.dumps({"meta": meta, "runs": runs}, indent=1, default=float),
                                      encoding="utf-8")
    (OUT / "e2_summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=1),
                                         encoding="utf-8")
    print(f"done in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
