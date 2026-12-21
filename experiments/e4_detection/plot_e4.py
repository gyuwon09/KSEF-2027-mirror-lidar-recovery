"""E4 figure: final decision of the full chain per object (all three scene sets pooled, all R),
one panel per surface-return model. Run run_e4.py first."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
runs = json.loads((HERE / "results" / "e4_runs.json").read_text(encoding="utf-8"))["runs"]
STATUS = [("restored", "restored"), ("rejected", "rejected (not a mirror)"), ("not_curved", "held: not curved"), ("no_rim", "held: no rim"),
          ("insufficient", "held: insufficient"), ("undecided", "held: undecided"), ("no_sphere", "no sphere")]
COLOR = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#bdbdbd"]  # categorical slots 1-6, grey for "nothing found"
KINDS = [("mirror", "mirror"), ("glass_cap", "transparent cap"), ("glass_pane", "glass pane"),
         ("foliage", "foliage"), ("ball", "opaque ball"), ("none", "no object")]

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
for ax, model in zip(axes, "AB"):
    for y, (kind, label) in enumerate(KINDS):
        rs = [r for r in runs if r["kind"] == kind and r["model"] == model]
        left = 0.0
        for (st, _), c in zip(STATUS, COLOR):
            f = sum(r["status"] == st for r in rs) / len(rs)
            if f > 0:
                ax.barh(y, f, left=left, height=0.62, color=c, edgecolor="white", linewidth=2)
                if f >= 0.08:
                    ax.text(left + f / 2, y, f"{f * 100:.0f}%", ha="center", va="center", fontsize=7, color="#191919")
            left += f
        ax.text(1.01, y, f"n={len(rs)}", va="center", fontsize=7, color="#666666")
    ax.set_yticks(range(len(KINDS)), [k[1] for k in KINDS], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"], fontsize=8)
    ax.set_title(f"surface-return model {model}", fontsize=9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
used = [i for i, (st, _) in enumerate(STATUS) if any(r["status"] == st for r in runs)]
handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[i]) for i in used]
fig.legend(handles, [STATUS[i][1] for i in used], loc="lower center", ncol=4, fontsize=7.5, frameon=False,
           bbox_to_anchor=(0.5, -0.02), handlelength=1.0, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.08, 0.98, 1))
out = HERE / "e4_decisions.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("wrote", out)
