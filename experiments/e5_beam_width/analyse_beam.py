"""E5 (beam width) — analysis of results/beam_runs.json.

1. Reproduction: the L2 half must equal E3 (same streams) for the radius error at every k.
2. E3 part, conditional views: the first k whose estimate passes the E3 rule is used
   (as in E3); a run that never passes is held. Per physics, model and R: radius error,
   pass rate, restoration error of the view-0 ghosts with the oracle region, recall,
   moved normals, purity of the surface set, and the upper bound with the true sphere.
3. False confidence: the rule passes (predicted error <= 4.67 cm) but the actual median
   restoration error exceeds the success radius (5 cm).
4. Full decision chain (E4 part): status counts, recall, moved normals.
5. Paired test L3 vs L2 (Wilcoxon signed-rank on the k = 1 radius error, pairs = R x seed).

Run:  python experiments/e5_beam_width/analyse_beam.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
SUCCESS = 0.05


def med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else None


def stop(run):
    """First k whose estimate passes the rule (None if none)."""
    for p in run["prefix"]:
        if p["passes"]:
            return p
    return None


def main():
    D = json.loads((RES / "beam_runs.json").read_text(encoding="utf-8"))
    runs, meta = D["runs"], D["meta"]
    out = {"meta": meta}

    # 1. reproduction of E3 by the L2 half
    e3 = {(r["R"], r["model"], r["seed"]): r for r in
          json.loads((ROOT / "experiments/e3_multiview/results/e3_runs.json").read_text(encoding="utf-8"))["runs"]
          if r["scene"] == meta["scene"]}
    diffs, n = [], 0
    for r in runs:
        if r["physics"] != "L2":
            continue
        m = e3[(r["R"], r["model"], r["seed"])]
        for p, q in zip(r["prefix"], m["prefix"]):
            n += 1
            if (p["E_R"] is None) != (q["E_R_ray"] is None):
                diffs.append(np.inf)
            elif p["E_R"] is not None:
                diffs.append(abs(p["E_R"] - q["E_R_ray"]))
    out["reproduction"] = {"n_compared": n, "max_abs_diff_E_R_percent": float(max(diffs)) if diffs else 0.0}
    print(f"[1] L2 vs E3: {n} (run, k) pairs, max |ΔE_R| = {out['reproduction']['max_abs_diff_E_R_percent']:.2e} %")

    # 2./3. E3 part with conditional views
    rows = []
    print("\n[2] E3 part, conditional views (first k passing the rule), oracle region")
    print("phys model R | E_R k=1 | pass | k_used | err median [cm] | recall | moved/1e6 | surf purity k=1 | true-sphere err | false conf.")
    for ph in ("L2", "L3"):
        for model in meta["models"]:
            for R in meta["radii"]:
                sel = [r for r in runs if r["physics"] == ph and r["model"] == model and r["R"] == R]
                st = [stop(r) for r in sel]
                ok = [(r, p) for r, p in zip(sel, st) if p is not None]
                err = [p["ray"]["err_after_median"] for _, p in ok if p["ray"]]
                rec = [p["ray"]["S_recovery_percent"] for _, p in ok if p["ray"]]
                nn = sum(r["view0"]["n_valid"] - r["view0"]["n_ghost"] for r, _ in ok)
                moved = sum(p["ray"]["moved_normal"] for _, p in ok if p["ray"])
                fc = sum(1 for _, p in ok if p["ray"] and p["ray"]["err_after_median"] > SUCCESS)
                row = {"physics": ph, "model": model, "R": R, "n": len(sel),
                       "E_R_k1_median": med([r["prefix"][0]["E_R"] for r in sel]),
                       "pass_rate": len(ok) / len(sel),
                       "k_used_mean": float(np.mean([p["k"] for _, p in ok])) if ok else None,
                       "err_median_cm": med(err) * 100 if err else None,
                       "recall_median_percent": med(rec),
                       "moved_per_million": moved / nn * 1e6 if nn else None,
                       "surface_purity_k1_median": med([r["prefix"][0]["surface"]["frac_surface"] for r in sel
                                                        if r["prefix"][0]["surface"]]),
                       "true_sphere_err_median_cm": med([r["true"]["err_after_median"] for r in sel]) * 100,
                       "false_confidence": fc, "n_pass": len(ok),
                       "mixed_view0_median": med([r["view0"]["n_mixed"] for r in sel]),
                       "dual_beams_view0_median": med([r["view0"]["n_dual_beams"] for r in sel])}
                rows.append(row)
                f = lambda v, d=2: "—" if v is None else f"{v:.{d}f}"  # noqa: E731
                print(f"{ph} {model} {R:>3} | {f(row['E_R_k1_median'])} % | {row['pass_rate']:.2f} | {f(row['k_used_mean'], 1)} | "
                      f"{f(row['err_median_cm'])} | {f(row['recall_median_percent'], 1)} | {f(row['moved_per_million'], 1)} | "
                      f"{f(row['surface_purity_k1_median'], 3)} | {f(row['true_sphere_err_median_cm'])} | {fc}/{len(ok)}")
    out["e3_part"] = rows
    tot = {ph: (sum(r["false_confidence"] for r in rows if r["physics"] == ph),
                sum(r["n_pass"] for r in rows if r["physics"] == ph)) for ph in ("L2", "L3")}
    out["false_confidence_total"] = {ph: {"n": a, "of_passing": b} for ph, (a, b) in tot.items()}
    print(f"\n[3] false confidence (passes, actual error > 5 cm): L2 {tot['L2'][0]}/{tot['L2'][1]}, L3 {tot['L3'][0]}/{tot['L3'][1]}")

    # non-surface points: where they lie relative to the true sphere
    ns = [r["prefix"][0]["surface"]["dist_median_nonsurface"] for r in runs
          if r["physics"] == "L3" and r["prefix"][0]["surface"] and r["prefix"][0]["surface"]["dist_median_nonsurface"] is not None]
    out["l3_nonsurface_dist_median_cm"] = med(ns) * 100 if ns else None
    if ns:
        print(f"    L3 surface sets: non-surface returns lie a median {med(ns) * 100:.1f} cm outside the true sphere")

    # 4. full decision chain
    print("\n[4] full decision chain (E4 part)")
    sysrows = []
    for ph in ("L2", "L3"):
        for model in meta["models"]:
            sel = [r for r in runs if r["physics"] == ph and r["model"] == model]
            c = Counter(r["system"]["status"] for r in sel)
            rest = [r for r in sel if r["system"]["status"] == "restored"]
            nn = sum(r["system"]["n_normal"] for r in sel)
            moved = sum(r["system"]["moved_normal"] for r in sel)
            ng = sum(r["system"]["n_ghost"] for r in rest)
            row = {"physics": ph, "model": model, "n": len(sel), "status": dict(c),
                   "recall_restored": sum(r["system"]["TP"] for r in rest) / ng if ng else None,
                   "within5_restored": sum(r["system"]["within5"] for r in rest) / max(1, sum(r["system"]["TP"] for r in rest)) if rest else None,
                   "err_median_restored_cm": med([r["system"]["err_median"] for r in rest]) * 100 if rest else None,
                   "moved_per_million": moved / nn * 1e6, "moved_total": moved,
                   "ghost_held_fraction": sum(r["system"]["held_ghost"] for r in sel) / max(1, sum(r["system"]["n_ghost"] for r in sel))}
            sysrows.append(row)
            print(f"{ph} {model}: {dict(sorted(c.items()))}; restored recall {row['recall_restored']}, "
                  f"err median {row['err_median_restored_cm']} cm, moved {moved} ({row['moved_per_million']:.1f}/1e6), "
                  f"ghosts held {row['ghost_held_fraction']:.3f}")
    out["system"] = sysrows

    # 5. paired test on the k = 1 radius error
    print("\n[5] paired Wilcoxon, k = 1 radius error, L3 vs L2")
    tests = []
    for model in meta["models"]:
        a, b = [], []
        for R in meta["radii"]:
            for s in meta["seeds"]:
                x = [r for r in runs if r["model"] == model and r["R"] == R and r["seed"] == s]
                l2 = next(r for r in x if r["physics"] == "L2")["prefix"][0]["E_R"]
                l3 = next(r for r in x if r["physics"] == "L3")["prefix"][0]["E_R"]
                if l2 is not None and l3 is not None:
                    a.append(l2), b.append(l3)
        st = wilcoxon(b, a, alternative="greater") if len(a) >= 5 else None
        t = {"model": model, "n_pairs": len(a), "median_L2": med(a), "median_L3": med(b),
             "frac_L3_worse": float(np.mean(np.array(b) > np.array(a))) if a else None,
             "p_one_sided": float(st.pvalue) if st else None}
        tests.append(t)
        p_txt = "—" if t["p_one_sided"] is None else f"{t['p_one_sided']:.2e}"
        print(f"model {model}: n = {len(a)}, median E_R L2 {t['median_L2']:.2f} % vs L3 {t['median_L3']:.2f} %, "
              f"L3 worse in {t['frac_L3_worse']:.0%}, p = {p_txt}")
    out["paired_test"] = tests

    (RES / "beam_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {RES / 'beam_summary.json'}")


if __name__ == "__main__":
    main()
