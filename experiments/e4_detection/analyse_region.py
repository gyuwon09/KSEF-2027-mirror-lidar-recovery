"""E4-A analysis: choose the rim margin on the calibration set, evaluate the region methods.

Margin rule (safety first, design §6.13), on the calibration set, pooled over R, models and
K ∈ {1, 5}, over the runs that pass the E3 sufficiency rule (only those reach the rim step):
the LARGEST margin (smallest confirmed region) whose ghost recall stays within 0.5 %p of the
oracle region and whose rate of moved normal returns exceeds the oracle's by at most 1e-5.
(A first version pooled every run with a sphere, including the insufficient ones whose bad
spheres move normal returns whatever the margin; it chose the largest margin tried. See README.)
The confirmation set (region_runs_confirm.json, a fourth geometry) is run after the margin
is fixed.

Reported per scene set: rim success rate, rim radius / axis error, and for each region method
the pooled ghost recall (restored ghosts / all ghosts of view 0), moved normal returns per
million, held ghosts, and the fraction of ghosts restored within 5 cm. Both for every run with
a sphere and for the runs that pass the E3 sufficiency rule (the case that is actually used).

Run:  python experiments/e4_detection/analyse_region.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
runs = json.loads((HERE / "results" / "region_runs.json").read_text(encoding="utf-8"))["runs"]
_confirm = HERE / "results" / "region_runs_confirm.json"
if _confirm.exists():
    runs += json.loads(_confirm.read_text(encoding="utf-8"))["runs"]
rule = json.loads((ROOT / "experiments/e3_multiview/results/e3_summary.json").read_text(encoding="utf-8"))["adopted_rule"]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "e3_multiview"))
from analyse_e3 import passes  # noqa: E402
from cmlr.estimation.sufficiency import SufficiencyThresholds  # noqa: E402

RULE = SufficiencyThresholds(**rule)
MARGINS = [f"rim{m * 100:+.0f}" for m in json.loads((HERE / "results" / "region_runs.json").read_text(encoding="utf-8"))["meta"]["margins_m"]]
TOL = 1e-5
RECALL_LOSS = 0.005


def samples(tag, only_pass=False, K=None, model=None, R=None):
    out = []
    for r in runs:
        if r["scene"] != tag or (model and r["model"] != model) or (R and r["R"] != R):
            continue
        for k, o in r["K"].items():
            if (K and int(k) != K) or not o.get("methods"):
                continue
            if only_pass and not passes(o["indicators"], RULE):
                continue
            out.append(o)
    return out


def pooled(ss, method):
    g = sum(o["methods"][method]["n_ghost"] for o in ss)
    nn = sum(o["methods"][method]["n_normal"] for o in ss)
    tp = sum(o["methods"][method]["TP"] for o in ss)
    mv = sum(o["methods"][method]["moved_normal"] for o in ss)
    w5 = sum(o["methods"][method]["within5"] for o in ss)
    hg = sum(o["methods"][method]["held_ghost"] for o in ss)
    runs_mv = sum(o["methods"][method]["moved_normal"] > 0 for o in ss)
    return {"n_samples": len(ss), "recall": tp / g if g else float("nan"), "within5": w5 / g if g else float("nan"),
            "held_ghost": hg / g if g else float("nan"), "moved_normal_per_million": mv / nn * 1e6 if nn else float("nan"),
            "samples_with_moved_normal": int(runs_mv)}


def rim_stats(ss):
    ok = [o for o in ss if o["region"]["ok"]]
    rr = [o["rim_radius_err"] for o in ok]
    ax = [o["rim_axis_err_deg"] for o in ok]
    reasons = {}
    for o in ss:
        if not o["region"]["ok"]:
            reasons[o["region"]["reason"]] = reasons.get(o["region"]["reason"], 0) + 1
    return {"n": len(ss), "ok_rate": len(ok) / len(ss) if ss else float("nan"),
            "rim_radius_err_cm_median": float(np.median(rr) * 100) if rr else None,
            "rim_radius_err_cm_p5_p95": [float(np.percentile(rr, 5) * 100), float(np.percentile(rr, 95) * 100)] if rr else None,
            "rim_axis_err_deg_median": float(np.median(ax)) if ax else None, "fail_reasons": reasons}


def main():
    cal = samples("calibration", only_pass=True)
    orc = pooled(cal, "oracle")
    base = orc["moved_normal_per_million"]
    sweep = {m: pooled(cal, m) for m in MARGINS}
    order = sorted(MARGINS, key=lambda m: float(m[3:]))
    okm = [m for m in order if sweep[m]["moved_normal_per_million"] - base <= TOL * 1e6
           and sweep[m]["recall"] >= orc["recall"] - RECALL_LOSS]
    adopted = okm[-1] if okm else order[0]
    old = pooled(samples("calibration"), "oracle")["moved_normal_per_million"]
    sweep_all = {m: pooled(samples("calibration"), m) for m in MARGINS}
    summary = {"rule": rule, "margin_rule": f"largest margin with calibration (rule-passing) recall >= oracle - {RECALL_LOSS} and moved-normal rate <= oracle + {TOL:g}",
               "calibration_oracle_recall": orc["recall"], "calibration_sweep_all_runs": sweep_all,
               "calibration_oracle_moved_per_million_all_runs": old,
               "calibration_oracle_moved_per_million": base, "calibration_sweep": sweep,
               "adopted": adopted, "adopted_margin_m": float(adopted[3:]) / 100.0, "sets": {}}
    methods = ["oracle", adopted, "hull", "whole"]
    for tag in ("calibration", "evaluation", "holdout", "eval_fw1", "eval_fw6", "confirm"):
        if not any(r["scene"] == tag for r in runs):
            continue
        entry = {}
        for only_pass in (False, True):
            key = "passing_rule" if only_pass else "all_with_sphere"
            ss = samples(tag, only_pass)
            entry[key] = {"rim": rim_stats(ss), "methods": {m: pooled(ss, m) for m in methods},
                          "by_model_K": {f"{mdl}_K{K}": {m: pooled(samples(tag, only_pass, K, mdl), m) for m in methods}
                                         for mdl in "AB" for K in (1, 5)}}
            entry[key]["rim_by_model_K"] = {f"{mdl}_K{K}": rim_stats(samples(tag, only_pass, K, mdl)) for mdl in "AB" for K in (1, 5)}
        summary["sets"][tag] = entry
    (HERE / "results" / "region_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")

    print("calibration sweep, rule-passing runs (moved normal per million; oracle %.2f, recall %.4f):" % (base, orc["recall"]))
    for m in order:
        s = sweep[m]
        print(f"  {m}: moved {s['moved_normal_per_million']:.2f}  recall {s['recall']:.4f}  within5 {s['within5']:.4f}")
    print("adopted", adopted)
    for tag, e in summary["sets"].items():
        for key, v in e.items():
            print(f"\n[{tag} / {key}] rim ok {v['rim']['ok_rate']:.3f} (n={v['rim']['n']}), radius err median "
                  f"{v['rim']['rim_radius_err_cm_median']} cm, axis {v['rim']['rim_axis_err_deg_median']}°, fails {v['rim']['fail_reasons']}")
            for m, s in v["methods"].items():
                print(f"   {m:7s} recall {s['recall']:.3f} within5 {s['within5']:.3f} held {s['held_ghost']:.3f} "
                      f"moved/1e6 {s['moved_normal_per_million']:.1f} (samples with moves {s['samples_with_moved_normal']}/{s['n_samples']})")


if __name__ == "__main__":
    main()
