"""Figures for E2 from results/e2_summary.json (run run_e2.py first).

Fig. 1  median restoration error vs R, one panel per (model, F), one line per method
Fig. 2  radius error E_R vs R, one panel per (model, F), one line per estimator
Lines show the median over 30 seeds and the band the inter-quartile range.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
# reference palette (dataviz skill), fixed slot per entity; the upper bound is neutral grey
COLOR = {"ray": "#257de0", "odr": "#f47230", "linear": "#00b894", "plane": "#f2a600", "true": "#666666"}
LABEL = {"ray": "proposed (ray residual)", "odr": "B3 orthogonal (ref. doc.)", "linear": "linear",
         "plane": "B2 plane (Shadow Boxing type)", "true": "upper bound (true sphere)"}
TEXT, GRID = "#191919", "#e5e5e5"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9c9c9c")
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fmt(v, _):
    return f"{v:g}"


def panel_plot(summary, panels, keys, getter, ylabel, fname, ylog=True):
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.0), sharey=True)
    for ax, (model, F) in zip(axes, panels):
        rows = sorted([s for s in summary if s["model"] == model and s["F"] == F], key=lambda s: s["R"])
        R = [s["R"] for s in rows]
        for k in keys:
            stats = [getter(s, k) for s in rows]
            xs = [r for r, st in zip(R, stats) if st["median"] is not None]
            med = [st["median"] for st in stats if st["median"] is not None]
            lo = [st["q25"] for st in stats if st["median"] is not None]
            hi = [st["q75"] for st in stats if st["median"] is not None]
            ls = "--" if k == "true" else "-"
            ax.fill_between(xs, lo, hi, color=COLOR[k], alpha=0.15, lw=0)
            ax.plot(xs, med, ls, color=COLOR[k], lw=2, marker="o", ms=4, label=LABEL[k])
        ax.set_xscale("log")
        ax.set_xticks(R)
        ax.xaxis.set_major_formatter(FuncFormatter(fmt))
        ax.xaxis.set_minor_formatter(NullFormatter())
        if ylog:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_formatter(FuncFormatter(fmt))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("curvature radius R [m]", fontsize=9, color=TEXT)
        ax.set_title(f"model {model}, {F} frame{'s' if F > 1 else ''}", fontsize=9, color=TEXT)
        style(ax)
    axes[0].set_ylabel(ylabel, fontsize=9, color=TEXT)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(keys), 3), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12 if len(keys) > 3 else 0.08, 1, 1))
    fig.savefig(HERE / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    summary = json.loads((RES / "e2_summary.json").read_text(encoding="utf-8"))["summary"]
    panels = [("B", 1), ("B", 10), ("A", 1), ("A", 10)]
    panel_plot(summary, panels, ["plane", "linear", "odr", "ray", "true"],
               lambda s, k: {kk: (v * 100 if isinstance(v, float) else v)
                             for kk, v in s[k]["err_after_median"].items()},
               "median restoration error [cm]", "e2_restoration_error.png")
    panel_plot(summary, panels, ["linear", "odr", "ray"], lambda s, k: s[f"E_R_{k}"],
               "radius error E_R [%]", "e2_radius_error.png")


if __name__ == "__main__":
    main()
