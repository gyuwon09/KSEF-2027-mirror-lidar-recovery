"""E3 figure: the adopted sufficiency indicator vs the actual median restoration error of the
view-0 ghosts, for the calibration (threshold chosen here), evaluation and holdout sets.
Only samples that pass the floor n_distinct >= 20 are drawn. Run analyse_e3.py first."""
import json
from pathlib import Path

import matplotlib
import matplotlib.transforms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
runs = json.loads((HERE / "results" / "e3_runs.json").read_text(encoding="utf-8"))["runs"]
rule = json.loads((HERE / "results" / "e3_summary.json").read_text(encoding="utf-8"))["adopted_rule"]
if rule.get("e_pred_max") is not None:
    key, thr, xlabel, scale = "e_pred", rule["e_pred_max"] * 100, "predicted restoration error [cm]", 100
else:
    key, thr, xlabel, scale = "z_curv", rule["z_min"], "curvature statistic z", 1
COLOR = {"A": "#f47230", "B": "#257de0"}
scenes = [s for s in ("calibration", "evaluation", "holdout") if any(r["scene"] == s for r in runs)]
fig, axes = plt.subplots(1, len(scenes), figsize=(3.4 * len(scenes), 3.3), sharey=True, sharex=True)
for ax, scene in zip(axes, scenes):
    for model in ("A", "B"):
        x, e = [], []
        for r in runs:
            if r["scene"] != scene or r["model"] != model:
                continue
            for p in r["prefix"]:
                i = p["indicators"]
                if p["ray"] is not None and i["n_distinct"] >= 20 and np.isfinite(i[key] or np.nan):
                    x.append(max(i[key] * scale, 0.1))
                    e.append(p["ray"]["err_after_median"] * 100)
        ax.scatter(x, e, s=9, color=COLOR[model], alpha=0.55, lw=0, label=f"surface-return model {model}")
    ax.axhline(5, color="#666666", lw=1, ls="--")
    ax.axvline(thr, color="#191919", lw=1)
    tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(thr * 1.1, 0.04, f"threshold {thr:.2f}", fontsize=7.5, color="#191919", transform=tr)
    ax.text(0.02, 5.6, "5 cm", fontsize=8, color="#666666", transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData))
    ax.set_xscale("log"); ax.set_yscale("log")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); a.set_minor_formatter(NullFormatter())
    ax.set_title(f"{scene} set", fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color="#e5e5e5", lw=0.6); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
axes[0].set_ylabel("median restoration error, view 0 [cm]", fontsize=9)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.07, 1, 1))
out = HERE / "e3_indicator_vs_error.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("wrote", out)
