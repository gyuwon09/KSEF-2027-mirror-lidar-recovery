"""E3 analysis: calibrate the sufficiency thresholds, then evaluate (design §8.5).

1. Calibration set only: for every indicator choose the loosest threshold such that among
   the (run, prefix) samples that pass, at least 95 % are "good" (median restoration error
   of the view-0 ghosts <= 5 cm with the proposed estimator) and at least 20 samples pass.
   Rule selection, also on the calibration set only: indicators with calibration AUC < 0.8
   are discarded; among the remaining single-indicator rules and their AND-combinations,
   the rule with the highest calibration recall at precision >= 95 % is adopted (with the
   floor n_distinct >= 20 always applied).
2. Evaluation set: AUC of every indicator, and the decision quality of each rule.
3. Strategies on the evaluation set, with the calibrated combined rule
      single       view 0 only; hold if not sufficient
      conditional  add views in schedule order until sufficient; hold if never (K_max = 4)
      all-views    always all 5 views; hold if not sufficient
   plus the forced single view (no hold) for reference.
4. Proposed (ray) vs reference-document (odr) estimator with all 5 views
   (paired Wilcoxon, Holm over the 8 cells).

Run:  python experiments/e3_multiview/analyse_e3.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cmlr.estimation.sufficiency import SufficiencyThresholds  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
GOOD = 0.05
TARGET_PRECISION = 0.95
MIN_PASS = 20
# indicator -> +1 if larger is better, -1 if smaller is better
INDICATORS = {"n_distinct": +1, "kappa": -1, "z_curv": +1, "e_pred": -1}


def samples(runs):
    out = []
    for r in runs:
        for p in r["prefix"]:
            if p["ray"] is None:
                continue
            row = {k: p["indicators"][k] for k in INDICATORS}
            row["good"] = p["ray"]["err_after_median"] <= GOOD
            out.append(row)
    return out


def auc(x, y, sign):
    """P(score of a good sample > score of a bad sample), score = sign * x (ties count 1/2)."""
    x = sign * np.asarray(x, float)
    y = np.asarray(y, bool)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    pos, neg = x[y], x[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.r_[pos, neg]
    ranks = np.argsort(np.argsort(allv)).astype(float) + 1
    # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def calibrate(sm, name, sign):
    """Thresholds are chosen on the samples that pass the always-applied floor n_distinct >= 20
    (fits from 4-7 points have meaningless covariances; M4 review)."""
    if name != "n_distinct":
        sm = [s for s in sm if s["n_distinct"] >= 20]
    x = np.array([s[name] for s in sm], float)
    g = np.array([s["good"] for s in sm], bool)
    ok = np.isfinite(x)
    best = None
    for t in np.unique(x[ok]):
        passing = ok & ((x >= t) if sign > 0 else (x <= t))
        if passing.sum() < MIN_PASS:
            continue
        if g[passing].mean() >= TARGET_PRECISION:
            # loosest: smallest t for "larger is better", largest t for "smaller is better"
            if best is None or (sign > 0 and t < best) or (sign < 0 and t > best):
                best = float(t)
    return best


def passes(ind, th: SufficiencyThresholds):
    def f(v):
        return v is not None and np.isfinite(v)
    return ((th.n_min is None or ind["n_distinct"] >= th.n_min)
            and (th.kappa_max is None or (f(ind["kappa"]) and ind["kappa"] <= th.kappa_max))
            and (th.z_min is None or (f(ind["z_curv"]) and ind["z_curv"] >= th.z_min))
            and (th.e_pred_max is None or (f(ind["e_pred"]) and ind["e_pred"] <= th.e_pred_max)))


def decision_quality(sm, rule):
    acc = np.array([rule(s) for s in sm], bool)
    g = np.array([s["good"] for s in sm], bool)
    return {"n": len(sm), "accept_rate": float(acc.mean()),
            "precision": float(g[acc].mean()) if acc.any() else float("nan"),
            "recall": float(acc[g].mean()) if g.any() else float("nan"),
            "false_accept_rate": float((acc & ~g).sum() / max((~g).sum(), 1))}


def run_bootstrap(runs, th, n_boot=2000, seed=0):
    """95 % intervals for precision and false-accept rate, resampling whole runs (the prefixes
    of one run share their data, so they are not independent samples)."""
    units = []
    for r in runs:
        units.append([(passes(p["indicators"], th), p["ray"]["err_after_median"] <= GOOD)
                      for p in r["prefix"] if p["ray"] is not None])
    rng = np.random.default_rng(seed)
    prec, far = [], []
    for _ in range(n_boot):
        flat = [x for i in rng.integers(0, len(units), len(units)) for x in units[i]]
        a = np.array(flat, bool)
        acc, g = a[:, 0], a[:, 1]
        if acc.any():
            prec.append(g[acc].mean())
        far.append((acc & ~g).sum() / max((~g).sum(), 1))
    return {"precision_95ci": [float(v) for v in np.percentile(prec, [2.5, 97.5])],
            "false_accept_95ci": [float(v) for v in np.percentile(far, [2.5, 97.5])]}


def strategies(runs, th):
    rows = []
    for R in sorted({r["R"] for r in runs}):
        for model in ("A", "B"):
            rs = [r for r in runs if r["R"] == R and r["model"] == model]
            row = {"R": R, "model": model, "n_runs": len(rs),
                   "true_err_median_cm": float(np.median([r["true"]["err_after_median"] for r in rs]) * 100)}
            for name in ("forced_single", "single", "conditional", "all_views"):
                errs, held, views = [], 0, []
                for r in rs:
                    P = r["prefix"]
                    if name == "forced_single":
                        k = 1 if P[0]["ray"] is not None else None
                    elif name == "single":
                        k = 1 if passes(P[0]["indicators"], th) else None
                    elif name == "all_views":
                        k = 5 if passes(P[4]["indicators"], th) else None
                    else:
                        k = next((p["k"] for p in P if passes(p["indicators"], th)), None)
                    views.append(k if k is not None else (1 if name in ("single", "forced_single") else 5))
                    if k is None or P[k - 1]["ray"] is None:
                        held += 1
                        continue
                    errs.append(P[k - 1]["ray"]["err_after_median"])
                errs = np.array(errs)
                row[name] = {
                    "accepted_runs": int(len(errs)), "held_runs": int(held),
                    "err_median_cm": float(np.median(errs) * 100) if len(errs) else None,
                    "err_p90_cm": float(np.percentile(errs, 90) * 100) if len(errs) else None,
                    "good_among_accepted": float(np.mean(errs <= GOOD)) if len(errs) else None,
                    "good_runs_fraction": float(np.sum(errs <= GOOD) / len(rs)),
                    "mean_views": float(np.mean(views)),
                }
            rows.append(row)
    return rows


def estimator_comparison(runs):
    cells = []
    for R in sorted({r["R"] for r in runs}):
        for model in ("A", "B"):
            rs = [r for r in runs if r["R"] == R and r["model"] == model]
            pr = [(r["prefix"][4]["ray"]["err_after_median"], r["prefix"][4]["odr"]["err_after_median"],
                   r["prefix"][4]["E_R_ray"], r["prefix"][4]["E_R_odr"]) for r in rs
                  if r["prefix"][4]["ray"] is not None and r["prefix"][4]["odr"] is not None]
            if len(pr) < 10:
                continue
            a = np.array(pr)
            st = wilcoxon(a[:, 0], a[:, 1]) if np.any(a[:, 0] != a[:, 1]) else None
            cells.append({"R": R, "model": model, "n": len(pr),
                          "err_ray_cm": float(np.median(a[:, 0]) * 100), "err_odr_cm": float(np.median(a[:, 1]) * 100),
                          "E_R_ray": float(np.median(a[:, 2])), "E_R_odr": float(np.median(a[:, 3])),
                          "ray_better_fraction": float(np.mean(a[:, 0] < a[:, 1])),
                          "p": float(st.pvalue) if st is not None else 1.0})
    order = sorted(range(len(cells)), key=lambda i: cells[i]["p"])
    run_max = 0.0
    for j, i in enumerate(order):
        run_max = max(run_max, min(1.0, (len(cells) - j) * cells[i]["p"]))
        cells[i]["p_holm"] = run_max
    return cells


def main():
    data = json.loads((RES / "e3_runs.json").read_text(encoding="utf-8"))
    runs = data["runs"]
    cal = [r for r in runs if r["scene"] == "calibration"]
    ev = [r for r in runs if r["scene"] == "evaluation"]
    ho = [r for r in runs if r["scene"] == "holdout"]
    sm_cal, sm_ev, sm_ho = samples(cal), samples(ev), samples(ho)

    thresholds = {name: calibrate(sm_cal, name, sign) for name, sign in INDICATORS.items()}
    auc_cal = {name: auc([s[name] for s in sm_cal], [s["good"] for s in sm_cal], sign)
               for name, sign in INDICATORS.items()}
    usable = [n for n in ("kappa", "z_curv", "e_pred") if auc_cal[n] >= 0.8 and thresholds[n] is not None]
    field = {"kappa": "kappa_max", "z_curv": "z_min", "e_pred": "e_pred_max"}
    candidates = []
    for mask in range(1, 2 ** len(usable)):
        names = [n for i, n in enumerate(usable) if mask >> i & 1]
        cand = SufficiencyThresholds(n_min=20, **{field[n]: thresholds[n] for n in names})
        q = decision_quality(sm_cal, lambda s, c=cand: passes(s, c))
        candidates.append({"criteria": names, "calibration": q, "rule": cand})
    feasible = [c for c in candidates if c["calibration"]["precision"] >= TARGET_PRECISION]
    chosen = max(feasible, key=lambda c: c["calibration"]["recall"]) if feasible else None
    th = chosen["rule"] if chosen else SufficiencyThresholds(n_min=20, e_pred_max=0.0)
    single_rules = {
        name: (lambda s, n=name, sg=sign, t=thresholds[name]:
               t is not None and np.isfinite(s[n]) and (s[n] >= t if sg > 0 else s[n] <= t))
        for name, sign in INDICATORS.items()}
    summary = {
        "good_definition": f"median restoration error of view-0 ghosts <= {GOOD * 100:.0f} cm (proposed estimator)",
        "calibration_rule": f"loosest threshold with precision >= {TARGET_PRECISION} and >= {MIN_PASS} passing samples",
        "n_samples": {"calibration": len(sm_cal), "evaluation": len(sm_ev), "holdout": len(sm_ho)},
        "good_rate": {"calibration": float(np.mean([s["good"] for s in sm_cal])),
                      "evaluation": float(np.mean([s["good"] for s in sm_ev])),
                      "holdout": float(np.mean([s["good"] for s in sm_ho])) if sm_ho else None},
        "thresholds": thresholds,
        "usable_indicators": usable,
        "rule_candidates_calibration": [{"criteria": c["criteria"], **c["calibration"]} for c in candidates],
        "adopted_rule": th.as_dict(),
        "auc": {name: {tag: auc([s[name] for s in sm], [s["good"] for s in sm], sign)
                       for tag, sm in (("calibration", sm_cal), ("evaluation", sm_ev), ("holdout", sm_ho)) if sm}
                for name, sign in INDICATORS.items()},
        "auc_within_model": {f"{tag}/{m}": {name: auc([s[name] for s in samples([r for r in rs if r["model"] == m])],
                                                      [s["good"] for s in samples([r for r in rs if r["model"] == m])], sign)
                                            for name, sign in INDICATORS.items()}
                             for tag, rs in (("calibration", cal), ("evaluation", ev), ("holdout", ho)) if rs
                             for m in ("A", "B")},
        "decision_evaluation": {**{name: decision_quality(sm_ev, rule) for name, rule in single_rules.items()},
                                "adopted": decision_quality(sm_ev, lambda s: passes(s, th)),
                                "all_calibrated_AND": decision_quality(sm_ev, lambda s: passes(s, SufficiencyThresholds(
                                    n_min=20, kappa_max=thresholds["kappa"], z_min=thresholds["z_curv"],
                                    e_pred_max=thresholds["e_pred"])))},
        "decision_holdout": ({**{name: decision_quality(sm_ho, rule) for name, rule in single_rules.items()},
                              "adopted": decision_quality(sm_ho, lambda s: passes(s, th))} if sm_ho else None),
        "precision_ci_run_bootstrap": {tag: run_bootstrap(rs, th) for tag, rs in (("evaluation", ev), ("holdout", ho)) if rs},
        "strategies_evaluation": strategies(ev, th),
        "strategies_holdout": strategies(ho, th) if ho else None,
        "estimator_all_views_evaluation": estimator_comparison(ev),
    }
    (RES / "e3_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("thresholds", "usable_indicators", "rule_candidates_calibration",
                                              "adopted_rule", "decision_evaluation", "decision_holdout",
                                              "precision_ci_run_bootstrap", "auc", "auc_within_model")}, indent=1))
    for row in summary["strategies_evaluation"] + (summary["strategies_holdout"] or []):
        print(row["R"], row["model"], {k: (v["accepted_runs"], v["err_median_cm"] and round(v["err_median_cm"], 1),
                                           v["good_runs_fraction"], round(v["mean_views"], 2))
                                       for k, v in row.items() if isinstance(v, dict)})
    for c in summary["estimator_all_views_evaluation"]:
        print(c)


if __name__ == "__main__":
    main()
