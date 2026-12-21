"""E1 — recovery with a KNOWN sphere (design §8.1).

Purpose: verify the restoration formula P = M + H(P' - M) on a full OS1-32 scan.
This is a reference experiment for the formula only; it is not an automatic
detection result (the true C, R and rim are given to the algorithm).

Parts
  A. noiseless ranges                          -> formula must be exact
  B. datasheet range noise, 30 seeds           -> error propagated by the formula
  C. single tangent plane at the apex vs R     -> why per-beam normals are needed
  D. sensitivity to sphere-parameter errors    -> input for the E2 thresholds

Run:  python experiments/e1_known_sphere/run_e1.py
Outputs go to experiments/e1_known_sphere/results/.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cmlr  # noqa: E402
from cmlr.correction import SphereModel, recover_plane, recover_sphere  # noqa: E402
from cmlr.evaluation import recovery_metrics  # noqa: E402
from cmlr.scene.presets import e1_scene  # noqa: E402
from cmlr.sensor import OusterOS1  # noqa: E402
from cmlr.sim import RayKind, trace  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
SEEDS = list(range(30))
EPS_R = 0.05  # classification tolerance ε_r [m]
SUCCESS = 0.05  # "correctly restored" radius [m]


def flat(a):
    return a.reshape((-1,) + a.shape[2:])


def evaluate(tr, rho, model):
    res = recover_sphere(tr.origins, tr.dirs, rho, model, eps_r=EPS_R)
    measured = tr.origins + rho[..., None] * tr.dirs
    valid = np.isfinite(rho)
    return recovery_metrics(flat(measured), flat(res.point), flat(tr.true_point), flat(res.cls),
                            flat(tr.ghost_mask), flat(valid), flat(res.held), SUCCESS), res


def summarize(vals):
    v = np.asarray(vals, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lidar = OusterOS1()
    scene, mirror = e1_scene()
    tr = trace(scene, lidar.rays())
    truth_model = SphereModel(mirror.center, mirror.radius, mirror.axis, mirror.alpha)
    names = [o.name for o in scene.objects]

    kinds = {k.name: int(np.sum(tr.kind == k)) for k in RayKind}
    ghost_targets = {}
    for idx in np.unique(tr.obj2[tr.ghost_mask]):
        ghost_targets[names[idx]] = int(np.sum(tr.obj2[tr.ghost_mask] == idx))
    g = tr.ghost_mask
    inc = np.degrees(np.arccos(np.clip(-np.sum(tr.dirs[g] * tr.normal1[g], -1), -1, 1)))

    scene_info = {
        "sensor": "Ouster OS1-32 Rev6 model, 1024x10, uniform beams (assumed)",
        "mirror": {"R_m": mirror.radius, "width_m": 2 * mirror.half_width, "apex": mirror.apex.tolist(),
                   "axis": mirror.axis.tolist(), "alpha_deg": float(np.degrees(mirror.alpha)),
                   "sagitta_mm": mirror.sagitta * 1e3},
        "beam_counts": kinds,
        "ghost_targets": ghost_targets,
        "incidence_deg": summarize(inc),
        "t2_m": summarize(tr.t2[g]),
    }

    # ---- A. noiseless --------------------------------------------------------
    rho0 = tr.path_length
    part_a, res_a = evaluate(tr, rho0, truth_model)

    # ---- B. datasheet noise ------------------------------------------------------
    per_seed = []
    err_pool = []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        sigma = lidar.range_precision(rho0 + lidar.range_offset)
        rho = rho0 + rng.normal(0.0, 1.0, rho0.shape) * np.nan_to_num(sigma)
        m, res = evaluate(tr, rho, truth_model)
        per_seed.append(m)
        err_pool.append(np.linalg.norm(res.point[g] - tr.true_point[g], axis=1))
    keys = ["precision", "recall", "RMSE_before", "RMSE_after", "eta_percent", "err_after_median",
            "err_after_p95", "S_recovery_percent", "normal_moved_percent"]
    part_b = {k: summarize([m[k] for m in per_seed]) for k in keys}
    err_pool = np.concatenate(err_pool)

    # ---- C. single tangent plane at the apex, as a function of R -----------------
    part_c = []
    for R in [0.5, 1.0, 2.0, 4.0, 8.0]:
        sc, mr = e1_scene(radius=R)
        t = trace(sc, lidar.rays())
        gm = t.ghost_mask
        mdl = SphereModel(mr.center, mr.radius, mr.axis, mr.alpha)
        sph = recover_sphere(t.origins[gm], t.dirs[gm], t.path_length[gm], mdl, eps_r=EPS_R)
        pla = recover_plane(t.origins[gm], t.dirs[gm], t.path_length[gm], mr.apex, mr.axis, eps_r=EPS_R)
        e_s = np.linalg.norm(sph.point - t.true_point[gm], axis=1)
        e_p = np.linalg.norm(pla.point - t.true_point[gm], axis=1)
        e_0 = np.linalg.norm(t.measured_point[gm] - t.true_point[gm], axis=1)
        part_c.append({"R_m": R, "sagitta_mm": mr.sagitta * 1e3, "n_ghost": int(gm.sum()),
                       "before_median_m": float(np.median(e_0)),
                       "sphere_median_m": float(np.median(e_s)), "sphere_max_m": float(e_s.max()),
                       "plane_median_m": float(np.median(e_p)), "plane_p95_m": float(np.percentile(e_p, 95)),
                       "plane_max_m": float(e_p.max())})

    # ---- D. sensitivity to sphere-parameter errors (apex kept fixed) ------------
    part_d = []
    for rel in [-0.10, -0.05, -0.01, 0.01, 0.05, 0.10]:
        R2 = mirror.radius * (1 + rel)
        mdl = SphereModel(mirror.apex - R2 * mirror.axis, R2, mirror.axis, np.arcsin(min(0.999, mirror.half_width / R2)))
        res = recover_sphere(tr.origins, tr.dirs, rho0, mdl, eps_r=EPS_R)
        ok = g & (res.cls == 2)
        e = np.linalg.norm(res.point[ok] - tr.true_point[ok], axis=1)
        part_d.append({"R_error_percent": rel * 100, "restored": int(ok.sum()), "of": int(g.sum()),
                       "median_m": float(np.median(e)), "p95_m": float(np.percentile(e, 95)), "max_m": float(e.max())})
    for shift_mm in [5, 10, 20]:
        lateral = np.cross(mirror.axis, [0, 0, 1.0])
        lateral /= np.linalg.norm(lateral)
        C2 = mirror.center + shift_mm * 1e-3 * lateral
        mdl = SphereModel(C2, mirror.radius, mirror.axis, mirror.alpha)
        res = recover_sphere(tr.origins, tr.dirs, rho0, mdl, eps_r=EPS_R)
        ok = g & (res.cls == 2)
        e = np.linalg.norm(res.point[ok] - tr.true_point[ok], axis=1)
        part_d.append({"center_lateral_shift_mm": shift_mm, "restored": int(ok.sum()), "of": int(g.sum()),
                       "median_m": float(np.median(e)), "p95_m": float(np.percentile(e, 95)), "max_m": float(e.max())})

    results = {
        "experiment": "E1 known-sphere recovery",
        "code_version": cmlr.__version__, "python": platform.python_version(), "numpy": np.__version__,
        "eps_r_m": EPS_R, "success_radius_m": SUCCESS, "seeds": SEEDS,
        "scene": scene_info, "A_noiseless": part_a, "B_datasheet_noise": part_b,
        "B_error_pool": {"n": int(err_pool.size), "median_m": float(np.median(err_pool)),
                         "p95_m": float(np.percentile(err_pool, 95)), "rms_m": float(np.sqrt(np.mean(err_pool**2)))},
        "C_tangent_plane_vs_R": part_c, "D_parameter_sensitivity": part_d,
    }
    (OUT / "e1_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    make_figures(tr, res_a, mirror, part_c, part_d)
    print(json.dumps({k: results[k] for k in ["A_noiseless", "B_error_pool"]}, indent=2))
    print(json.dumps(scene_info, indent=2))
    print(json.dumps(part_c, indent=2))
    print(json.dumps(part_d, indent=2))


def make_figures(tr, res, mirror, part_c, part_d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    g = tr.ghost_mask
    direct = (tr.kind == RayKind.DIRECT)
    P_direct = tr.measured_point[direct]
    Pg = tr.measured_point[g]
    Pr = res.point[g]
    Pt = tr.true_point[g]

    # Room surfaces (floor, ceiling, walls) are drawn only where they are not
    # horizontal, so that the scan rings on the floor/ceiling do not hide the points.
    sel = (P_direct[:, 2] > -0.95) & (P_direct[:, 2] < 2.45)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.4))
    panels = [("(a) 보정 전", Pg, "tab:red", "반사 오류점 P'"),
              ("(b) 보정 후 (알려진 구면)", Pr, "tab:blue", "복원점 P")]
    for a, (title, pts, col, lab) in zip(ax, panels):
        a.scatter(P_direct[sel, 0], P_direct[sel, 1], s=0.3, c="0.75", label="직접 귀환점 (벽·물체)")
        if col == "tab:blue":
            a.scatter(Pt[:, 0], Pt[:, 1], s=22, facecolors="none", edgecolors="k", linewidths=0.6,
                      label="실제 위치 (정답)")
        a.scatter(pts[:, 0], pts[:, 1], s=4, c=col, label=lab)
        a.scatter([0], [0], marker="^", s=50, c="k", label="센서")
        a.scatter([mirror.apex[0]], [mirror.apex[1]], marker="s", s=30, c="tab:green", label="거울")
        a.set_title(title)
        a.set_xlabel("x [m]")
        a.set_ylabel("y [m]")
        a.set_aspect("equal")
        a.set_xlim(-6.5, 9.5)
        a.set_ylim(-6.5, 6.5)
        a.legend(loc="upper left", fontsize=7, markerscale=1.5, framealpha=0.9)
    fig.suptitle("E1: 알려진 구면으로 복원 (위에서 본 그림. 회색 직접 귀환점은 바닥·천장 제외,"
                 " 반사 오류점·복원점은 바닥·천장 포함)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "e1_topview.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    Rs = [c["R_m"] for c in part_c]
    ax.plot(Rs, [c["plane_median_m"] * 100 for c in part_c], "o-", label="중앙값")
    ax.plot(Rs, [c["plane_p95_m"] * 100 for c in part_c], "o--", label="95% 백분위")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Rs)
    ax.set_xticklabels([f"{r:g}" for r in Rs])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("곡률반경 R [m] (거울 폭 0.85 m)")
    ax.set_ylabel("복원 오차 [cm]")
    ax.set_title("정점 접평면 하나로 복원했을 때의 오차\n(광선별 접평면은 수치 오차 수준. 표 C 참고)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "e1_plane_vs_sphere.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
