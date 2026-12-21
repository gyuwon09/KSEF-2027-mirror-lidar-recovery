"""Build the interactive 3D scene viewer (a single self-contained HTML file).

Scenes (``--scene``):
    teddy  (default) the room and mirror of the E3 evaluation geometry with one large teddy
           bear (1.3 m) beside the mirror (`cmlr.scene.teddy.teddy_scene`). Display scene.
    e3     the E3 evaluation scene itself (three target objects), as used in the experiments.
Sensor physics (``--physics``):
    L3     (default) finite beam footprint: 24 sub-rays per beam, 9.5 mm exit diameter,
           0.18° divergence, echoes summed into waveform peaks (mixed pixels, edge dual
           returns; `cmlr.sim.beam`).
    L2     thin beams, as in the experiments E0–E4 (`cmlr.sim.returns`). ``--scene e3
           --physics L2`` reproduces the random streams of `run_e3.py` (seed 0 by default).

For every mirror radius R and surface-return model (A/B) the script simulates the scene,
runs the M3/M4 pipeline for k = 1..5 viewpoints and exports:

    scene      room, target objects, true mirror cap and rim, the 5 sensor poses
    view 0     one dual-return frame classified by ground truth (direct / mirror surface /
               ghost P' / true position P), plus sample beam paths S -> M -> P and M -> P'
    per k      surface set used for the fit, estimated spheres (proposed ray-residual and
               reference ODR), sufficiency indicators, restored points of the view-0 ghosts
               with the estimated sphere and with the plane baseline (Shadow Boxing type)

The reflecting region is the ground-truth one (as in E2/E3, before M5).
Three.js r147 (MIT) is inlined from tools/viewer/vendor, so the file opens offline.

Run:  python tools/viewer/build_viewer.py [--scene teddy|e3] [--physics L3|L2] [--seed 0] [--out ...]
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "e3_multiview"))

import run_e3 as E3  # noqa: E402
from cmlr.correction import (  # noqa: E402
    PointClass, SphereModel, fit_plane, recover_observations, recover_observations_plane)
from cmlr.estimation import estimate_sphere  # noqa: E402
from cmlr.estimation.sufficiency import assess  # noqa: E402
from cmlr.preprocessing import Observations  # noqa: E402
from cmlr.scene.presets import e1_scene  # noqa: E402
from cmlr.scene.primitives import Ball, Box  # noqa: E402
from cmlr.scene.teddy import TeddyBear, teddy_scene  # noqa: E402
from cmlr.sensor.ouster_model import OusterOS1  # noqa: E402
from cmlr.sim import ReturnModel, ReturnType, capture, orbit_poses  # noqa: E402
from cmlr.sim.beam import BeamFootprint  # noqa: E402

N_PATHS = 14


def f32(a) -> str:
    """Base64 of a float32 array (row-major), the compact transport format of the viewer."""
    return base64.b64encode(np.ascontiguousarray(np.asarray(a, np.float32)).tobytes()).decode()


def u8(a) -> str:
    return base64.b64encode(np.ascontiguousarray(np.asarray(a, np.uint8)).tobytes()).decode()


def u16(a) -> str:
    return base64.b64encode(np.ascontiguousarray(np.asarray(a, "<u2")).tobytes()).decode()


def ray_sphere_t(S, d, C, R):
    """Nearest positive intersection distance (NaN if the ray misses)."""
    oc = S - C
    b = np.sum(d * oc, axis=1)
    disc = b * b - (np.sum(oc * oc, axis=1) - R * R)
    with np.errstate(invalid="ignore"):
        t = -b - np.sqrt(disc)
    return np.where(disc >= 0, t, np.nan)


def passes(ind: dict, rule: dict) -> bool:
    """The adopted sufficiency rule of E3 (analyse_e3.py, adopted_rule)."""
    def ok(v):
        return v is not None and np.isfinite(v)
    return ((rule.get("n_min") is None or ind["n_distinct"] >= rule["n_min"])
            and (rule.get("kappa_max") is None or (ok(ind["kappa"]) and ind["kappa"] <= rule["kappa_max"]))
            and (rule.get("z_min") is None or (ok(ind["z_curv"]) and ind["z_curv"] >= rule["z_min"]))
            and (rule.get("e_pred_max") is None or (ok(ind["e_pred"]) and ind["e_pred"] <= rule["e_pred_max"])))


def rule_text(rule: dict) -> str:
    parts = [f"서로 다른 빔 ≥ {rule['n_min']}"] if rule.get("n_min") is not None else []
    if rule.get("z_min") is not None:
        parts.append(f"z ≥ {rule['z_min']:.1f}")
    if rule.get("e_pred_max") is not None:
        parts.append(f"예상 복원 오차 ≤ {rule['e_pred_max'] * 100:.2f} cm")
    if rule.get("kappa_max") is not None:
        parts.append(f"κ ≤ {rule['kappa_max']:.1f}")
    return ", ".join(parts)


def scene_geometry(scene, mirror):
    boxes, balls, teddy = [], [], []
    for o in scene.objects:
        if isinstance(o, TeddyBear):
            teddy = o.describe()
        if isinstance(o, Box):
            boxes.append({"name": o.name, "center": o.center.tolist(), "half": o.half_size.tolist(),
                          "rot": o.rotation.T.reshape(-1).tolist(), "reflectivity": o.material.reflectivity})
        elif isinstance(o, Ball):
            balls.append({"name": o.name, "center": o.center.tolist(), "radius": float(o.radius),
                          "reflectivity": o.material.reflectivity})
    return {"boxes": boxes, "balls": balls, "teddy": teddy,
            "mirror": {"center": mirror.center.tolist(), "radius": float(mirror.radius),
                       "axis": mirror.axis.tolist(), "alpha": float(mirror.alpha),
                       "half_width": float(mirror.half_width), "frame_width": float(mirror.frame_width),
                       "apex": mirror.apex.tolist(), "sagitta": float(mirror.sagitta),
                       "frame_reflectivity": mirror.frame_material.reflectivity,
                       "back_reflectivity": mirror.back_material.reflectivity}}


def make_scene(scene_kind: str, R: float):
    geom = E3.SCENES["evaluation"]
    if scene_kind == "e3":
        scene, mirror = e1_scene(radius=R, **geom)
    else:
        scene, mirror, _ = teddy_scene(R, **geom)
    return scene, mirror


def simulate(scene, mirror, model: str, physics: str, rng):
    """Frames of all views (view-by-view, so only one view's sub-ray traces are in memory)
    and the centre-beam trace and ground-truth region of every view."""
    mi = scene.objects.index(mirror)
    session = capture(scene, orbit_poses(mirror.apex, E3.VIEWS_DEG), E3.FRAMES_PER_VIEW, ReturnModel(model), rng,
                      physics=physics, lidar=OusterOS1())
    views = [(tr, session.region(v, mi)) for v, tr in enumerate(session.traces)]
    return session.frames, [int(v) for v in session.view_ids], views


def build_config(task):
    R, model, seed, rule, scene_kind, physics = task
    scene, mirror = make_scene(scene_kind, R)
    rng = np.random.default_rng([seed, int(R * 10), E3.MODELS.index(model), 3])
    frames, fview, views = simulate(scene, mirror, model, physics, rng)

    # ---- view 0, frame 0: what the sensor records ------------------------------------
    f0 = frames[0]
    obs0 = Observations.from_frames([f0])
    region0 = views[0][1]
    gt = f0.gt_type.reshape(2, -1)
    gp = f0.gt_point.reshape(2, -1, 3)
    meas = obs0.S[None] + obs0.rho[..., None] * obs0.d[None]
    ok = np.isfinite(obs0.rho)
    layers = {}
    for name, code in (("direct", ReturnType.DIRECT), ("surface", ReturnType.MIRROR_SURFACE),
                       ("ghost", ReturnType.GHOST), ("false_alarm", ReturnType.FALSE_ALARM)):
        m = ok & (gt == code)
        layers[name] = f32(meas[m])
    # mixed pixels (L3 only): peaks whose energy comes from more than one kind of return
    pur = getattr(f0, "purity", None)
    if pur is not None:
        layers["mixed"] = f32(meas[ok & (pur.reshape(2, -1) < 0.9)])
    else:
        layers["mixed"] = f32(np.zeros((0, 3)))
    ghost = ok & (gt == ReturnType.GHOST)
    layers["truth"] = f32(gp[ghost])
    # per-ghost links (same order as the ghost / truth layers): beam origin and true mirror point M
    gb = np.nonzero(ghost)[1]
    tg = ray_sphere_t(obs0.S[gb], obs0.d[gb], mirror.center, mirror.radius)
    links = {"ghost_S": f32(obs0.S[gb]), "ghost_M": f32(obs0.S[gb] + tg[:, None] * obs0.d[gb]),
             "ghost_pix": u16(gb)}
    # range image of view 0, frame 0 (H x W): near / far range [mm], ground-truth return type, oracle region
    H, W = f0.range_mm.shape[1:]
    rho = obs0.rho
    with np.errstate(invalid="ignore"):
        near = np.where(np.isfinite(rho).any(0), np.nanmin(np.where(ok, rho, np.inf), 0), np.nan)
        far = np.where(ok.sum(0) == 2, np.nanmax(np.where(ok, rho, -np.inf), 0), np.nan)
    first_is_near = np.where(ok[0] & ok[1], rho[0] <= rho[1], ok[0])
    t_near = np.where(first_is_near, gt[0], gt[1])
    t_far = np.where(ok.sum(0) == 2, np.where(first_is_near, gt[1], gt[0]), 0)
    mm = lambda r: np.clip(np.nan_to_num(np.round(r * 1000.0), nan=0.0), 0, 65535)  # noqa: E731
    rimg = {"H": int(H), "W": int(W), "near": u16(mm(near)), "far": u16(mm(far)),
            "type_near": u8(t_near), "type_far": u8(t_far), "region": u8(region0)}

    # sample beam paths through the true mirror (S -> M -> P, M -> P')
    k_idx, b_idx = np.nonzero(ghost)
    order = np.argsort(np.random.default_rng(seed).random(len(b_idx)))[:N_PATHS * 4]
    paths = []
    for kk, bb in zip(k_idx[order], b_idx[order]):
        S, d = obs0.S[bb], obs0.d[bb]
        t = ray_sphere_t(S[None], d[None], mirror.center, mirror.radius)[0]
        if not np.isfinite(t):
            continue
        paths.append(np.r_[S, S + t * d, gp[kk, bb], meas[kk, bb]])
        if len(paths) == N_PATHS:
            break

    # ---- estimates for k = 1..5 viewpoints -------------------------------------------
    F = E3.FRAMES_PER_VIEW
    per_k = []
    for k in range(1, len(views) + 1):
        obs = Observations.from_frames(frames[:k * F], views=fview[:k * F])
        est = estimate_sphere(obs, E3.PARAMS, np.random.default_rng([seed, k]))
        rep = assess(obs, est, E3.PARAMS.eps_s, E3.PARAMS.tau).as_dict()
        entry = {"k": k, "ok": bool(est.ok), "reason": est.reason, "indicators": rep,
                 "sufficient": bool(est.ok and passes(rep, rule))}
        if est.ok:
            X = obs.S[est.surface_beams] + est.surface_rho[:, None] * obs.d[est.surface_beams]
            entry["surface"] = f32(X)
            entry["surface_view"] = u8(obs.view_ids[est.surface_beams])
            entry["n_ransac"] = int(est.n_ransac_inliers)
            entry["n_aug"] = int(est.n_augmented)
            for e in ("ray", "odr"):
                fit = est.fits[e]
                entry[e] = {"center": fit.center.tolist(), "radius": float(fit.radius),
                            "E_R": abs(fit.radius - R) / R * 100,
                            "E_C": float(np.linalg.norm(fit.center - mirror.center))}
            # restoration of view-0 frame-0 ghosts with the proposed sphere
            rec = recover_observations(obs0, SphereModel(est.fits["ray"].center, est.fits["ray"].radius),
                                       region0, E3.PARAMS.eps_r)
            mov = ghost & (rec.cls == PointClass.GHOST)
            entry["restored"] = f32(rec.point[mov])
            mb = np.nonzero(mov)[1]
            te = ray_sphere_t(obs0.S[mb], obs0.d[mb], est.fits["ray"].center, est.fits["ray"].radius)
            entry["restored_truth"] = f32(gp[mov])
            entry["restored_M"] = f32(obs0.S[mb] + te[:, None] * obs0.d[mb])  # M on the estimated sphere
            entry["restored_S"] = f32(obs0.S[mb])
            entry["restored_pix"] = u16(mb)
            entry["restored_from"] = f32(meas[mov])  # the ghost P' each restored point came from
            err = np.linalg.norm(rec.point[mov] - gp[mov], axis=1)
            entry["restored_err"] = f32(err)
            entry["err_median"] = float(np.median(err)) if len(err) else None
            entry["recovered_frac"] = float(np.mean(err <= 0.05)) if len(err) else None
            entry["held_ghosts"] = int((ghost & rec.held).sum())
            # plane baseline (Shadow Boxing type) on the same surface set
            q, n = fit_plane(X, obs0.S[0])
            pr = recover_observations_plane(obs0, q, n, region0, E3.PARAMS.eps_r)
            pm = ghost & (pr.cls == PointClass.GHOST)
            entry["plane"] = f32(pr.point[pm])
            entry["plane_err_median"] = float(np.median(np.linalg.norm(pr.point[pm] - gp[pm], axis=1))) if pm.any() else None
            entry["plane_q"], entry["plane_n"] = q.tolist(), n.tolist()
        per_k.append(entry)

    # reference: restoration with the true sphere (upper bound of any estimate)
    rt = recover_observations(obs0, SphereModel(mirror.center, mirror.radius), region0, E3.PARAMS.eps_r)
    tm = ghost & (rt.cls == PointClass.GHOST)
    true_err = float(np.median(np.linalg.norm(rt.point[tm] - gp[tm], axis=1))) if tm.any() else None

    poses = [E3.view_pose(mirror.apex, phi) for phi in E3.VIEWS_DEG]
    return {"key": f"R{R:g}_{model}", "R": R, "model": model, "seed": seed,
            "scene": scene_geometry(scene, mirror),
            "sensors": [{"phi": phi, "S": p.S.tolist(), "Q": p.Q.T.reshape(-1).tolist()}
                        for phi, p in zip(E3.VIEWS_DEG, poses)],
            "counts": {k: int(len(base64.b64decode(v)) // 12) for k, v in layers.items()},
            "layers": layers, "links": links, "range_image": rimg, "paths": f32(np.array(paths)) if paths else "", "n_paths": len(paths),
            "true_err_median": true_err, "per_k": per_k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scene", choices=["teddy", "e3"], default="teddy")
    ap.add_argument("--physics", choices=["L3", "L2"], default="L3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reuse-data", action="store_true",
                    help="re-render the page from the data already in --out (template changes only, no simulation)")
    ap.add_argument("--out", default=str(HERE / "cmlr_viewer.html"))
    args = ap.parse_args()
    summ_path = ROOT / "experiments" / "e3_multiview" / "results" / "e3_summary.json"
    rule = {"n_min": 20, "z_min": 35.1, "e_pred_max": None, "kappa_max": None}
    if summ_path.exists():
        rule = json.loads(summ_path.read_text(encoding="utf-8"))["adopted_rule"]
    if args.reuse_data:
        old = Path(args.out).read_text(encoding="utf-8")
        i = old.index("window.CMLR_DATA = ") + len("window.CMLR_DATA = ")
        data = json.JSONDecoder().raw_decode(old, i)[0]
        write_html(data, args.out, time.time())
        return
    tasks = [(R, m, args.seed, rule, args.scene, args.physics) for R in E3.RADII for m in E3.MODELS]
    t0 = time.time()
    with Pool(max(1, min(len(tasks), (os.cpu_count() or 2) - 2, args.workers)), maxtasksperchild=1) as pool:
        configs = pool.map(build_config, tasks)
    doc = (ROOT / "docs" / "research_design.md").read_text(encoding="utf-8")
    m_ver = re.search(r"\| 문서 버전 \| (v[0-9.]+) \|", doc)
    data = {"generated": time.strftime("%Y-%m-%d %H:%M"), "seed": args.seed, "rule": rule, "rule_text": rule_text(rule),
            "doc_version": m_ver.group(1) if m_ver else "?", "eps_r": E3.PARAMS.eps_r, "success_radius": E3.SUCCESS,
            "scene_kind": args.scene, "physics": args.physics,
            "scene_title": "곰돌이 인형 장면" if args.scene == "teddy" else "E3 평가용 장면",
            "physics_text": ("L3 빔 발자국: 빔마다 부분 광선 24개(출사 지름 9.5 mm, 퍼짐 0.18° FWHM, 데이터시트 사본 값), "
                             "부분 광선의 메아리를 거리로 묶어 파형 정점으로 합성(혼합 픽셀, 가장자리 이중 귀환)"
                             if args.physics == "L3" else "L2 가는 빔: 빔마다 광선 1개(실험 E0–E4와 같은 모델)"),
            "footprint": BeamFootprint().as_dict() if args.physics == "L3" else None,
            "views_deg": list(E3.VIEWS_DEG), "frames_per_view": E3.FRAMES_PER_VIEW,
            "room": {"x": [-6.0, 9.0], "y": [-6.0, 6.0], "z": [-1.0, 2.5], "reflectivity": 0.4},
            "sensor": {"model": "Ouster OS1-32 Rev6", "channels": 32, "columns": 1024, "rate_hz": 10,
                       "vfov_deg": [-22.5, 22.5], "beam_offset_mm": 15.806, "min_range_m": 0.3,
                       "precision": "데이터시트 거리 정밀도 σ(r) (1–20 m에서 1 cm)"},
            "return_models": {"A": "입사각 10° 이내에서만 거울 표면 귀환 (검출 확률 1)",
                              "B": "거울 전체에서 약한 난반사 귀환 (ρ_m = 0.02)"},
            "configs": configs}
    write_html(data, args.out, t0)


def write_html(data: dict, out: str, t0: float) -> None:
    html = (HERE / "template.html").read_text(encoding="utf-8")
    html = html.replace("/*__THREE__*/", (HERE / "vendor" / "three.min.js").read_text(encoding="utf-8"))
    html = html.replace("/*__ORBIT__*/", (HERE / "vendor" / "OrbitControls.js").read_text(encoding="utf-8"))
    html = html.replace("/*__DATA__*/", "window.CMLR_DATA = " + json.dumps(data) + ";")
    Path(out).write_text(html, encoding="utf-8")
    print(f"wrote {out} ({Path(out).stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
