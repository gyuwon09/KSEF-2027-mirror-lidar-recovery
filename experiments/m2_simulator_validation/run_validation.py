"""Simulator validation V2–V4 (design §7.8): numbers and the V4 figure for the paper.

V2  range-noise statistics vs datasheet precision     (criterion: relative error <= 5 %)
V3  detection probability of a 10 % target             (criterion: ±2 %p at 45 m / 55 m)
V4  planar mirror (Shadow Boxing setting), qualitative (few mirror-surface returns,
    ghosts behind the mirror, global Householder recovery)

V2 and V3 check the implementation against the values it was calibrated on; they
are not an independent physical validation of the sensor.

Run: python experiments/m2_simulator_validation/run_validation.py
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cmlr  # noqa: E402
from cmlr.correction import recover_plane  # noqa: E402
from cmlr.scene import Box, InfinitePlane, Material, PlaneMirror, Scene  # noqa: E402
from cmlr.scene.presets import room  # noqa: E402
from cmlr.sensor import OusterOS1  # noqa: E402
from cmlr.sim import (DetectionCalibration, RayKind, ReturnModel, ReturnType,  # noqa: E402
                      compose_returns, trace)

OUT = Path(__file__).resolve().parent / "results"
NO_FA = dict(false_alarm_rate=0.0)


def sub_trace(tr, mask):
    kw = {f.name: (getattr(tr, f.name)[mask][None] if isinstance(getattr(tr, f.name), np.ndarray)
                   else getattr(tr, f.name)) for f in dataclasses.fields(tr)}
    return type(tr)(**kw)


def wall(distance, refl):
    s = Scene()
    s.add(InfinitePlane([distance, 0, 0], [-1, 0, 0], Material(refl), name="wall"))
    return s


def near_normal(tr, deg):
    cos = np.abs(np.sum(tr.dirs * tr.normal1, axis=-1))
    return (tr.kind == RayKind.DIRECT) & (cos >= np.cos(np.radians(deg)))


def v2(lidar):
    rows = []
    for dist, sig in [(0.6, 0.007), (10.0, 0.010), (30.0, 0.020), (60.0, 0.050)]:
        sc = wall(dist, 0.5)
        tr = trace(sc, lidar.rays())
        sub = sub_trace(tr, near_normal(tr, 20.0))
        rng = np.random.default_rng(100)
        e = np.concatenate([(f.path_length()[0] - f.gt_path[0])[f.valid[0]]
                            for f in (compose_returns(sc, sub, ReturnModel(**NO_FA), rng, lidar) for _ in range(80))])
        rows.append({"range_m": dist, "datasheet_sigma_cm": sig * 100, "n": int(e.size),
                     "measured_mean_cm": float(e.mean() * 100), "measured_std_cm": float(e.std() * 100),
                     "relative_error_percent": float((e.std() / sig - 1) * 100)})
    return rows


def v3(lidar):
    calib = DetectionCalibration()
    rows = []
    for dist in [40.0, 45.0, 50.0, 55.0, 60.0]:
        sc = wall(dist, 0.10)
        tr = trace(sc, lidar.rays())
        sub = sub_trace(tr, near_normal(tr, 1.0))
        cos = np.abs(np.sum(sub.dirs * sub.normal1, -1))
        rng = np.random.default_rng(200)
        hits = n = 0
        for _ in range(5000):
            f = compose_returns(sc, sub, ReturnModel(**NO_FA), rng, lidar)
            hits += int(f.valid[0].sum())
            n += f.valid.shape[-1]
        p_model = float(np.mean(calib.probability(0.1 * cos / (sub.t1) ** 2)))
        rows.append({"range_m": dist, "n": n, "detected_percent": hits / n * 100,
                     "model_percent": p_model * 100,
                     "datasheet": {45.0: ">= 90 %", 55.0: ">= 50 %"}.get(dist, "-")})
    return rows


def v4_scene():
    scene = Scene()
    room(scene)
    a = np.radians(12.0)
    c = np.array([3.0, 0.0, 0.3])
    pm = scene.add(PlaneMirror(c, [np.sin(a), -np.cos(a), 0], [0, 0, 1], 0.5, 0.5, name="mirror"))
    tgt = c + 2.6 * np.array([-np.cos(2 * a), -np.sin(2 * a), 0])
    scene.add(Box([tgt[0], tgt[1], -0.2], [0.3, 0.3, 0.8], material=Material(0.6), name="target"))
    return scene, pm


def v4(lidar):
    scene, pm = v4_scene()
    tr = trace(scene, lidar.rays())
    out = {}
    frames = {}
    for name in ["A", "B"]:
        f = compose_returns(scene, tr, ReturnModel(name, **NO_FA), np.random.default_rng(300), lidar)
        frames[name] = f
        mb = tr.kind == RayKind.MIRROR_OBJECT
        surf = (f.gt_type == ReturnType.MIRROR_SURFACE).any(0)
        gh = f.gt_type == ReturnType.GHOST
        both = surf & gh.any(0)
        P = f.points()[gh]
        tgt = gh & (np.broadcast_to(tr.obj2, gh.shape) == len(scene.objects) - 1)
        S = f.origins[None].repeat(2, 0)[tgt]
        d = f.dirs[None].repeat(2, 0)[tgt]
        res = recover_plane(S, d, f.path_length()[tgt], pm.center, pm.normal)
        err = np.linalg.norm(res.point - f.gt_point[tgt], axis=1)
        before = np.linalg.norm(f.points()[tgt] - f.gt_point[tgt], axis=1)
        out[name] = {"mirror_beams": int(mb.sum()), "surface_returns": int(surf.sum()),
                     "surface_fraction_percent": float(surf.mean() / mb.mean() * 100),
                     "ghosts_detected": int(gh.sum()), "dual_return_beams_on_mirror": int(both.sum()),
                     "ghosts_behind_mirror_percent": float(np.mean((P - pm.center) @ pm.normal < 0) * 100),
                     "target_ghosts": int(tgt.sum()),
                     "target_error_before_median_m": float(np.median(before)),
                     "target_error_after_median_m": float(np.median(err)),
                     "target_error_after_p95_m": float(np.percentile(err, 95))}
    figure_v4(scene, pm, frames["A"])
    return out


def figure_v4(scene, pm, f):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    P = f.points()
    T = f.gt_type
    zok = (P[..., 2] > -0.95) & (P[..., 2] < 2.45)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    d = (T == ReturnType.DIRECT) & zok
    ax.scatter(P[d][:, 0], P[d][:, 1], s=0.3, c="0.75", label="직접 귀환점")
    s = T == ReturnType.MIRROR_SURFACE
    ax.scatter(P[s][:, 0], P[s][:, 1], s=6, c="tab:green", label="거울 표면 귀환 (모델 A)")
    g = (T == ReturnType.GHOST) & zok
    ax.scatter(P[g][:, 0], P[g][:, 1], s=3, c="tab:red", label="반사 오류점 P'")
    e = pm.center[:2] + np.outer([-1, 1], pm.axis_u[:2] * pm.half_u)
    ax.plot(e[:, 0], e[:, 1], c="tab:green", lw=2, label="평면 거울")
    ax.scatter([0], [0], marker="^", s=50, c="k", label="센서")
    ax.set_aspect("equal")
    ax.set_xlim(-6.5, 9.5)
    ax.set_ylim(-6.5, 6.5)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("V4: 평면 거울 장면 (위에서 본 그림, 바닥·천장 제외)", fontsize=10)
    ax.legend(loc="upper left", fontsize=7, markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT / "v4_plane_mirror.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lidar = OusterOS1()
    res = {"code_version": cmlr.__version__, "return_model_defaults": ReturnModel().as_dict(),
           "calibration": {"threshold": DetectionCalibration().threshold,
                           "sigma_over_threshold": DetectionCalibration().sigma / DetectionCalibration().threshold},
           "V2": v2(lidar), "V3": v3(lidar), "V4": v4(lidar)}
    (OUT / "validation_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ["V2", "V3", "V4"]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
