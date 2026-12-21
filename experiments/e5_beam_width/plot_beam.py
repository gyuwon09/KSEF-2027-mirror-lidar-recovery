"""E5 (beam width) — figure: single-view (k = 1) sphere estimate, surface-return model B.

Left: radius error; right: median restoration error of the view-0 ghosts (oracle region).
Per radius, the median over seeds 0–9 (dots) and the per-seed values (small marks) for
  thin beams (L2), beam footprint (L3), and L3 refitted without the beams whose centre
  ray hits the rim frame or misses the mirror (post-hoc, ground truth).
Run:  python experiments/e5_beam_width/plot_beam.py   (after run_beam.py and diagnose_beam.py)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
COLOR = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, as in plot_e4.py
RADII = (0.5, 1.0, 2.0, 4.0)


def main():
    runs = json.loads((RES / "beam_diagnosis.json").read_text(encoding="utf-8"))["runs"]
    series = [("thin beam (L2)", "L2", "all"), ("beam footprint (L3)", "L3", "all"),
              ("L3, frame beams removed (oracle)", "L3", "centre_front")]
    metrics = [("E_R", "radius error  |R̂ − R| / R  [%]", 0.03, 60), ("err_median_cm", "restoration error, median [cm]", 0.8, 60)]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for ax, (key, label, lo, hi) in zip(axes, metrics):
        for j, ((name, ph, sub), c) in enumerate(zip(series, COLOR)):
            xs, ms = [], []
            for i, R in enumerate(RADII):
                v = [r["fits"][sub][key] for r in runs if r["physics"] == ph and r["model"] == "B" and r["R"] == R
                     and r["ok"] and r["fits"][sub]]
                x = i + (j - 1) * 0.22
                ax.scatter(np.full(len(v), x), np.clip(v, lo, hi), s=9, color=c, alpha=0.35, linewidths=0, zorder=2)
                xs.append(x), ms.append(np.median(v))
            ax.plot(xs, ms, "o", ms=8, color=c, mec="white", mew=2, label=name, zorder=3)
        if key == "err_median_cm":
            ax.axhline(5, color="#666666", lw=1, ls=(0, (4, 3)), zorder=1)
            ax.text(3.45, 5.4, "5 cm success radius", ha="right", va="bottom", fontsize=7, color="#666666")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.set_xticks(range(len(RADII)), [f"{R:g} m" for R in RADII], fontsize=8)
        ax.set_xlabel("mirror radius R", fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Single view (k = 1), surface-return model B, seeds 0–9", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = HERE / "e5_beam.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
