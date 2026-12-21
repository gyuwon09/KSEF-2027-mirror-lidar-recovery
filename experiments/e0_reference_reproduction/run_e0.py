"""E0 — reproduction of the reference figures quoted in the base document (design §5.2).

The base document quotes two tables from an unpublished source. Their sampling
assumptions are not stated, so each table is re-run under explicit interpretations
and the interpretation that matches is reported:

  Part 1 (table 1, radius error by viewpoint set)
      I-a  surface points drawn area-uniformly from the region where the incidence
           angle is <= 10° (model A), 200 points PER VIEW
      I-b  same, 200 points IN TOTAL (split over the views)
      I-c  single view, "10°" read as the angle ON THE SPHERE around the normal-incidence
           point instead of the incidence angle (alternative reading)
  Part 2 (table 2, mean radius by mirror width)
      II   200 points drawn area-uniformly from the WHOLE visible cap, single view
  Part 3 (OS1-32 beam pattern, not in the reference)
      III  the actual OS1-32 beams that meet the cap within 10°; repeated frames of a
           static sensor until >= 200 points per view (fixed beam directions)
  Part 4 (point count vs viewpoint spread, not in the reference)
      single view with 200 / 600 / 1800 points vs three views with 200 points each

Common: R = 1 m, sensor 4 m from the apex on the mirror axis (views rotated about the
apex in the horizontal plane), range noise N(0, σ²) along the beam, 300 repetitions.
Radius error e = |R̂ - R| / R. A fit "fails" if it raises (R² <= 0) or R̂ > 10 R; the
mean is reported over non-failed fits and the median over all fits (failure = +inf).

Run: python experiments/e0_reference_reproduction/run_e0.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cmlr  # noqa: E402
from cmlr.estimation.sphere_fit import fit_sphere_geometric, fit_sphere_linear  # noqa: E402
from cmlr.geometry import rotation_z  # noqa: E402
from cmlr.scene import MirrorPart, Scene, SphereMirror  # noqa: E402
from cmlr.sensor import OusterOS1, Pose  # noqa: E402
from cmlr.sim import trace  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
R_TRUE = 1.0
D_SENSOR = 4.0
REPS = 300
N_POINTS = 200
THETA_MAX = 10.0
VIEWSETS = {"single": (0.0,), "3 views 0/±20°": (0.0, 20.0, -20.0), "3 views 0/±30°": (0.0, 30.0, -30.0)}
SIGMAS = (0.005, 0.02)

# reference values quoted by the base document (design §5.2)
REF_T1 = {("single", 0.005): 8.4, ("single", 0.02): 60.0, ("3 views 0/±20°", 0.005): 0.7,
          ("3 views 0/±20°", 0.02): 3.1, ("3 views 0/±30°", 0.005): 0.6, ("3 views 0/±30°", 0.02): 2.6}
REF_T2 = [(0.52, 0.005, 0.81, (0.99, 0.03)), (0.85, 0.005, 0.97, (1.00, 0.01)),
          (0.85, 0.02, 0.70, (0.95, 0.04)), (1.29, 0.02, 0.94, (0.99, 0.02))]

# mirror: centre at the origin, apex at (R, 0, 0), axis +x
CENTER = np.zeros(3)
APEX = np.array([R_TRUE, 0.0, 0.0])


def sensor_position(phi_deg: float) -> np.ndarray:
    p = np.radians(phi_deg)
    return APEX + D_SENSOR * np.array([np.cos(p), np.sin(p), 0.0])


def sample_cap(rng, n, half_width, S, theta_max, region="incidence"):
    """Area-uniform points on the cap (axis +x) visible from S.

    region="incidence": incidence angle <= theta_max; region="sphere": angle on the sphere
    between the point's normal and the normal-incidence direction (S - C) <= theta_max.
    theta_max=None keeps the whole visible cap."""
    cos_a = np.sqrt(1.0 - (half_width / R_TRUE) ** 2)
    out, have = [], 0
    while have < n:
        u = rng.uniform(cos_a, 1.0, 8000)
        ph = rng.uniform(0.0, 2 * np.pi, 8000)
        s = np.sqrt(1.0 - u * u)
        nrm = np.c_[u, s * np.cos(ph), s * np.sin(ph)]
        M = CENTER + R_TRUE * nrm
        v = S - M
        cos_i = np.sum(nrm * v, axis=1) / np.linalg.norm(v, axis=1)
        if theta_max is None:
            keep = cos_i > 0
        elif region == "incidence":
            keep = cos_i >= np.cos(np.radians(theta_max))
        else:
            c0 = (S - CENTER) / np.linalg.norm(S - CENTER)
            keep = (cos_i > 0) & (nrm @ c0 >= np.cos(np.radians(theta_max)))
        out.append(M[keep])
        have += int(keep.sum())
    return np.concatenate(out)[:n]


def add_noise(rng, M, S, sigma):
    d = (M - S) / np.linalg.norm(M - S, axis=-1, keepdims=True)
    return M + rng.normal(0.0, sigma, (len(M), 1)) * d


def fit_both(X):
    out = {}
    try:
        _, R_lin, _ = fit_sphere_linear(X)
    except ValueError:
        R_lin = np.nan
    out["linear"] = R_lin
    try:
        R_geo = fit_sphere_geometric(X).radius
    except ValueError:
        R_geo = np.nan
    out["geometric"] = R_geo
    return out


def summarise(R_hat):
    R_hat = np.asarray(R_hat, float)
    fail = ~np.isfinite(R_hat) | (R_hat > 10 * R_TRUE)
    e = np.abs(R_hat - R_TRUE) / R_TRUE * 100
    e_all = np.where(fail, np.inf, e)
    ok = ~fail
    return {"mean_abs_err_percent": float(e[ok].mean()) if ok.any() else None,
            "mean_abs_err_se": float(e[ok].std(ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 1 else None,
            "median_abs_err_percent": float(np.median(e_all)),
            "p95_abs_err_percent": float(np.percentile(e_all, 95)),
            "mean_R": float(R_hat[ok].mean()) if ok.any() else None,
            "std_R": float(R_hat[ok].std(ddof=1)) if ok.sum() > 1 else None,
            "fail_percent": float(fail.mean() * 100)}


def run_uniform(views, n_per_view, sigma, half_width=0.425, theta_max=THETA_MAX, seed=0, region="incidence",
                reps=REPS):
    rng = np.random.default_rng(seed)
    res = {"linear": [], "geometric": []}
    for _ in range(reps):
        X = []
        for phi in views:
            S = sensor_position(phi)
            X.append(add_noise(rng, sample_cap(rng, n_per_view, half_width, S, theta_max, region), S, sigma))
        for k, v in fit_both(np.concatenate(X)).items():
            res[k].append(v)
    return {k: summarise(v) for k, v in res.items()}


# --- Part 3: OS1-32 beams --------------------------------------------------------
def os1_surface_beams(phi_deg, half_width=0.425):
    """Beam origins/dirs and noiseless mirror points of OS1-32 beams hitting the cap within θ_max."""
    lidar = OusterOS1()
    S = sensor_position(phi_deg)
    yaw = np.arctan2(*(APEX - S)[[1, 0]])  # lidar +x toward the apex
    pose = Pose(rotation_z(yaw), S)
    scene = Scene()
    scene.add(SphereMirror(CENTER, R_TRUE, np.array([1.0, 0, 0]), half_width, frame_width=0.0))
    tr = trace(scene, lidar.rays(pose))
    inc = np.degrees(np.arccos(np.clip(np.abs(np.sum(tr.dirs * tr.normal1, -1)), -1, 1)))
    sel = (tr.part1 == MirrorPart.FRONT) & (inc <= THETA_MAX)
    return tr.origins[sel], tr.dirs[sel], tr.t1[sel]


def run_os1(views, sigma, seed=0):
    rng = np.random.default_rng(seed)
    beams = {phi: os1_surface_beams(phi) for phi in views}
    per_frame = {phi: len(b[2]) for phi, b in beams.items()}
    frames = {phi: int(np.ceil(N_POINTS / max(c, 1))) for phi, c in per_frame.items()}
    res = {"linear": [], "geometric": []}
    for _ in range(REPS):
        X = []
        for phi, (o, d, t1) in beams.items():
            for _f in range(frames[phi]):
                X.append(o + (t1 + rng.normal(0.0, sigma, t1.shape))[:, None] * d)
        for k, v in fit_both(np.concatenate(X)).items():
            res[k].append(v)
    return {"beams_per_frame": per_frame, "frames_per_view": frames,
            **{k: summarise(v) for k, v in res.items()}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    part1, part3 = [], []
    for name, views in VIEWSETS.items():
        for sigma in SIGMAS:
            row = {"views": name, "sigma_cm": sigma * 100, "reference_percent": REF_T1[(name, sigma)]}
            row["I-a_per_view"] = run_uniform(views, N_POINTS, sigma)
            if len(views) > 1:
                row["I-b_total"] = run_uniform(views, int(np.ceil(N_POINTS / len(views))), sigma)
            else:
                row["I-c_sphere_angle"] = run_uniform(views, N_POINTS, sigma, region="sphere")
            part1.append(row)
            part3.append({"views": name, "sigma_cm": sigma * 100, **run_os1(views, sigma)})
            print(name, sigma, "done")
    part2 = []
    for width, sigma, ref_lin, ref_geo in REF_T2:
        r = run_uniform((0.0,), N_POINTS, sigma, half_width=width / 2, theta_max=None)
        part2.append({"width_m": width, "sigma_cm": sigma * 100, "reference_linear_mean_R": ref_lin,
                      "reference_geometric_mean_std": ref_geo, "II_whole_cap": r,
                      "I_10deg_region": run_uniform((0.0,), N_POINTS, sigma, half_width=width / 2)})
    part4 = []
    for sigma in SIGMAS:
        for views, n in [((0.0,), 200), ((0.0,), 600), ((0.0,), 1800), ((0.0, 20.0, -20.0), 200)]:
            part4.append({"views": list(views), "points_per_view": n, "total_points": n * len(views),
                          "sigma_cm": sigma * 100, **run_uniform(views, n, sigma, seed=1)})
    res = {"experiment": "E0 reference reproduction", "code_version": cmlr.__version__,
           "conditions": {"R_m": R_TRUE, "sensor_distance_m": D_SENSOR, "reps": REPS, "points": N_POINTS,
                          "theta_max_deg": THETA_MAX, "seed": 0},
           "part1_table1": part1, "part2_table2": part2, "part3_os1": part3, "part4_points_vs_views": part4}
    (OUT / "e0_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(res)


def _f(x, fmt="{:.1f}"):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def write_markdown(res):
    L = ["# E0 결과 표 (자동 생성)", "", "## 표 1 재현: 반경 오차 |R̂−R|/R [%]", "",
         "| 시점 | σ | 참고값 | I-a 기하 평균 ± SE / 중앙값 | I-b 기하 평균 / 중앙값 | I-c 기하 평균 ± SE | I-a 선형 평균 | 실패율 I-a 기하 |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res["part1_table1"]:
        a, b, c = r["I-a_per_view"], r.get("I-b_total"), r.get("I-c_sphere_angle")
        ag = a["geometric"]
        L.append(f"| {r['views']} | {r['sigma_cm']:g} cm | {r['reference_percent']:g} | "
                 f"{_f(ag['mean_abs_err_percent'])} ± {_f(ag['mean_abs_err_se'])} / {_f(ag['median_abs_err_percent'])} | "
                 + (f"{_f(b['geometric']['mean_abs_err_percent'])} / {_f(b['geometric']['median_abs_err_percent'])}"
                    if b else "—")
                 + " | " + (f"{_f(c['geometric']['mean_abs_err_percent'])} ± {_f(c['geometric']['mean_abs_err_se'])}"
                            if c else "—")
                 + f" | {_f(a['linear']['mean_abs_err_percent'])} | {_f(ag['fail_percent'])} |")
    L += ["", "## 표 2 재현: 평균 반경 [m] (단일 시점, 200점)", "",
          "| 폭 | σ | 참고 선형 | II 선형 | 참고 기하 | II 기하 | I(10°) 선형 | I(10°) 기하 |", "|---|---|---|---|---|---|---|---|"]
    for r in res["part2_table2"]:
        ii, i10 = r["II_whole_cap"], r["I_10deg_region"]
        rg = r["reference_geometric_mean_std"]
        L.append(f"| {r['width_m']:.2f} m | {r['sigma_cm']:g} cm | {r['reference_linear_mean_R']:.2f} | "
                 f"{_f(ii['linear']['mean_R'], '{:.2f}')} | {rg[0]:.2f} ± {rg[1]:.2f} | "
                 f"{_f(ii['geometric']['mean_R'], '{:.2f}')} ± {_f(ii['geometric']['std_R'], '{:.2f}')} | "
                 f"{_f(i10['linear']['mean_R'], '{:.2f}')} | "
                 f"{_f(i10['geometric']['mean_R'], '{:.2f}')} ± {_f(i10['geometric']['std_R'], '{:.2f}')} |")
    L += ["", "## OS1-32 빔 배치 (III): 반경 오차 [%]", "",
          "| 시점 | σ | 빔/프레임 (시점별) | 프레임/시점 | 기하 평균 / 중앙값 | 실패율 | 선형 평균 |", "|---|---|---|---|---|---|---|"]
    for r in res["part3_os1"]:
        L.append(f"| {r['views']} | {r['sigma_cm']:g} cm | {list(r['beams_per_frame'].values())} | "
                 f"{list(r['frames_per_view'].values())} | {_f(r['geometric']['mean_abs_err_percent'])} / "
                 f"{_f(r['geometric']['median_abs_err_percent'])} | {_f(r['geometric']['fail_percent'])} | "
                 f"{_f(r['linear']['mean_abs_err_percent'])} |")
    L += ["", "## 점 수 대 시점 구성 (Part 4): 기하 반경 오차 [%]", "",
          "| σ | 시점 | 시점당 점 | 전체 점 | 평균 ± SE | 중앙값 |", "|---|---|---|---|---|---|"]
    for r in res["part4_points_vs_views"]:
        g = r["geometric"]
        L.append(f"| {r['sigma_cm']:g} cm | {len(r['views'])}개 | {r['points_per_view']} | {r['total_points']} | "
                 f"{_f(g['mean_abs_err_percent'], '{:.2f}')} ± {_f(g['mean_abs_err_se'], '{:.2f}')} | "
                 f"{_f(g['median_abs_err_percent'], '{:.2f}')} |")
    (OUT / "e0_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
