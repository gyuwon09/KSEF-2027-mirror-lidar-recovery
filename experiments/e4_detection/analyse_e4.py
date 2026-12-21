"""E4-B analysis: decision outcome of the full chain per control object.

For every scene set, object and surface-return model: the distribution of the final status
(no_sphere / insufficient / no_rim / undecided / rejected / restored), the pooled number of
normal returns that were moved (the error the chain must avoid), the held returns, and for
the mirror the ghost recall and the fraction restored within 5 cm. Also the discrimination
ratio of every run that reached that step (mirror vs. transparent cap).

Run:  python experiments/e4_detection/analyse_e4.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
runs = json.loads((HERE / "results" / "e4_runs.json").read_text(encoding="utf-8"))["runs"]
STATUSES = ("no_sphere", "insufficient", "not_curved", "no_rim", "undecided", "rejected", "restored")
KINDS = ("mirror", "glass_cap", "glass_pane", "foliage", "ball", "none")


def block(rs):
    st = {s: sum(r["status"] == s for r in rs) for s in STATUSES}
    nn = sum(r["n_normal"] for r in rs)
    g = sum(r["n_ghost"] for r in rs)
    return {"n_runs": len(rs), "status": st,
            "moved_normal": int(sum(r["moved_normal"] for r in rs)),
            "moved_normal_per_million": sum(r["moved_normal"] for r in rs) / nn * 1e6 if nn else float("nan"),
            "runs_with_moved_normal": int(sum(r["moved_normal"] > 0 for r in rs)),
            "held_per_million": sum(r["held"] for r in rs) / max(nn + g, 1) * 1e6,
            "ghost_recall": sum(r["TP"] for r in rs) / g if g else None,
            "ghost_within5": sum(r["within5"] for r in rs) / g if g else None,
            "mean_views": float(np.mean([r["k_used"] for r in rs])) if rs else None}


def main():
    summary = {"sets": {}, "ratio": {}}
    for tag in ("calibration", "evaluation", "holdout", "confirm"):
        e = {}
        for kind in KINDS:
            for model in ("A", "B"):
                rs = [r for r in runs if r["scene"] == tag and r["kind"] == kind and r["model"] == model]
                if not rs:
                    continue
                e[f"{kind}_{model}"] = block(rs)
                if kind in ("mirror", "glass_cap"):
                    for R in sorted({r["R"] for r in rs}):
                        e[f"{kind}_{model}_R{R:g}"] = block([r for r in rs if r["R"] == R])
        summary["sets"][tag] = e
        for kind in ("mirror", "glass_cap"):
            ratios = [r["disc"]["ratio"] for r in runs if r["scene"] == tag and r["kind"] == kind
                      and r["disc"] and r["disc"]["decided"]]
            qs = [r["disc"]["q"] for r in runs if r["scene"] == tag and r["kind"] == kind and r["disc"]]
            summary["ratio"][f"{tag}_{kind}"] = {
                "n": len(ratios), "min": float(np.min(ratios)) if ratios else None,
                "median": float(np.median(ratios)) if ratios else None, "max": float(np.max(ratios)) if ratios else None,
                "q_median": float(np.median(qs)) if qs else None, "q_min": float(np.min(qs)) if qs else None}
    (HERE / "results" / "e4_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    for tag, e in summary["sets"].items():
        print(f"\n[{tag}]")
        for k, b in e.items():
            if "_R" in k:
                continue
            st = " ".join(f"{s}:{n}" for s, n in b["status"].items() if n)
            extra = "" if b["ghost_recall"] is None else f" recall {b['ghost_recall']:.3f} within5 {b['ghost_within5']:.3f}"
            print(f"  {k:13s} n={b['n_runs']:3d} {st:55s} moved {b['moved_normal']:5d} ({b['moved_normal_per_million']:.2f}/1e6) "
                  f"held/1e6 {b['held_per_million']:.0f} views {b['mean_views']:.1f}{extra}")
    print()
    for k, v in summary["ratio"].items():
        print(k, v)


if __name__ == "__main__":
    main()
