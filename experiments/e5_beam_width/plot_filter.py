"""테두리 빔 필터 결과 그림(E5 §5–6).

    python experiments/e5_beam_width/plot_filter.py
      → e5_layouts.png          두 배치(4 m 평가 장면, 1.1 m Shadow Boxing 배치)의 평면도
      → e5_filter_mask.png      한 프레임의 범위 영상에서 필터가 남기고 뺀 후보(정답 유형별)
      → e5_filter_results.png   빔 폭(L3)에서 필터 전후의 복원 오차(모델 B)

마지막 그림은 results/beam_runs*.json 을 읽고, 두 번째 그림은 시뮬레이션을 한 번씩 새로 돌린다(약 2분).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "e3_multiview"))

import run_e3 as E3  # noqa: E402
from cmlr.estimation import PipelineParams  # noqa: E402
from cmlr.estimation.edge_filter import edge_band_keep  # noqa: E402
from cmlr.preprocessing import Observations, split_returns  # noqa: E402
from cmlr.scene.presets import SB_GEOMETRY, e1_scene, sb_scene  # noqa: E402
from cmlr.scene.primitives import Ball, Box, SphereMirror  # noqa: E402
from cmlr.sensor import OusterOS1  # noqa: E402
from cmlr.sim import ReturnModel, ReturnType  # noqa: E402
from cmlr.sim.beam import compose_footprint, trace_footprint  # noqa: E402

plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False})
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"  # plot_e4.py, plot_beam.py와 같은 순서
RES = HERE / "results"
LAYOUTS = (("4 m 배치 (E3 평가 장면)", lambda R: e1_scene(radius=R, **E3.SCENES["evaluation"])),
           ("1.1 m 배치 (Shadow Boxing 배치)", lambda R: sb_scene(radius=R, **SB_GEOMETRY)))


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=MUTED, labelsize=8)


def layouts():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (title, mk) in zip(axes, LAYOUTS):
        scene, mirror = mk(1.0)
        # 시점별 센서 위치(거울 꼭짓점을 지나는 수직축 둘레 회전)
        for k, phi in enumerate(E3.VIEWS_DEG):
            S = E3.view_pose(mirror.apex, phi).S
            ax.plot(S[0], S[1], "o", ms=6 if k == 0 else 4, color=INK if k == 0 else MUTED, zorder=4)
            ax.annotate(f"{phi:+.0f}°" if k else "시점 0", (S[0], S[1]), (4, -10), textcoords="offset points",
                        fontsize=7, color=MUTED)
        # 거울: 테두리 원의 지름을 위에서 본 선분과 꼭짓점 법선
        a = mirror.axis[:2] / np.linalg.norm(mirror.axis[:2])
        t = np.array([-a[1], a[0]])
        w = mirror.half_width
        p, q = mirror.apex[:2] + w * t, mirror.apex[:2] - w * t
        ax.plot([p[0], q[0]], [p[1], q[1]], color=BLUE, lw=3, solid_capstyle="round", zorder=3)
        ax.annotate("", mirror.apex[:2] + 0.5 * a, mirror.apex[:2],
                    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1))
        ax.text(*(mirror.apex[:2] + np.array([0.08, 0.12])), "거울", color=BLUE, fontsize=8)
        # 물체
        for o in scene.objects:
            if isinstance(o, Box):
                c, h = o.center[:2], o.half_size[:2]
                ax.add_patch(plt.Rectangle(c - h, *(2 * h), fc="#cfd6dc", ec="#7d8790", lw=0.8, zorder=2))
            elif isinstance(o, Ball):
                ax.add_patch(plt.Circle(o.center[:2], o.radius, fc="#cfd6dc", ec="#7d8790", lw=0.8, zorder=2))
            elif type(o).__name__ == "TeddyBear":
                ax.add_patch(plt.Circle(o.base[:2], 0.35, fc="#e3c9a8", ec="#a07a4f", lw=0.8, zorder=2))
                ax.text(o.base[0], o.base[1] - 0.55, "곰 인형", ha="center", fontsize=7.5, color="#7a5a35")
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m] (센서 앞쪽)", fontsize=8, color=MUTED)
        ax.set_ylabel("y [m]", fontsize=8, color=MUTED)
        ax.grid(color=GRID, lw=0.6)
        _style(ax)
    axes[0].set_xlim(-1.0, 5.0); axes[0].set_ylim(-5.0, 1.5)
    axes[1].set_xlim(-1.2, 1.8); axes[1].set_ylim(-2.0, 1.0)
    fig.tight_layout()
    fig.savefig(HERE / "e5_layouts.png", dpi=200)
    plt.close(fig)


def filter_mask():
    P = PipelineParams()
    lidar = OusterOS1()
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4))
    for ax, (title, mk) in zip(axes, LAYOUTS):
        scene, mirror = mk(1.0)
        rng = np.random.default_rng(3)
        ft = trace_footprint(scene, lidar, E3.view_pose(mirror.apex, 0.0))
        frame = compose_footprint(scene, ft, ReturnModel("B"), rng)
        obs = Observations.from_frames([frame])
        sp = split_returns(obs, P.tau)
        keep = edge_band_keep(sp.dual, sp.rho_near, obs.frame, obs.pixel, obs.image_shape, P.beam_exit_diameter,
                              P.beam_divergence_deg, P.col_spacing_deg, P.row_spacing_deg)
        gt = frame.gt_type.reshape(2, -1)
        slot = np.nanargmin(np.where(np.isfinite(obs.rho), obs.rho, np.inf), axis=0)
        surf = gt[slot, np.arange(gt.shape[1])] == ReturnType.MIRROR_SURFACE
        H, W = obs.image_shape
        cat = np.zeros(H * W, int)  # 0 후보 아님
        cat[sp.dual & ~keep & surf] = 1  # 뺀 표면
        cat[sp.dual & ~keep & ~surf] = 2  # 뺀 비표면(테두리 등)
        cat[sp.dual & keep & surf] = 3  # 남긴 표면
        cat[sp.dual & keep & ~surf] = 4  # 남긴 비표면
        # 시점 0의 정면(방위각 0°)이 영상 양 끝 열에 걸리므로, 반 바퀴 돌려 정면을 가운데에 둔다
        img = np.roll(cat.reshape(H, W), W // 2, axis=1)
        cols = np.flatnonzero((img > 0).any(axis=0))
        # 시점 0에서 거울은 영상 가운데 근처 한 덩어리이다. 가장 큰 연속 구간을 잘라 보여 준다.
        groups = np.split(cols, np.flatnonzero(np.diff(cols) > 3) + 1)
        g = max(groups, key=len)
        c0, c1 = max(g[0] - 6, 0), min(g[-1] + 7, W)
        colors = ["#ffffff", "#b9c2ca", "#3d4650", BLUE, ORANGE]
        from matplotlib.colors import ListedColormap
        ax.imshow(img[:, c0:c1], cmap=ListedColormap(colors), vmin=-0.5, vmax=4.5, aspect="auto",
                  interpolation="nearest")
        n = [int((cat == k).sum()) for k in range(5)]
        ax.set_title(f"{title}, R = 1 m, 모델 B, 빔 폭 있음(L3), 프레임 1개 — "
                     f"남긴 표면 {n[3]}, 남긴 비표면 {n[4]}, 뺀 표면 {n[1]}, 뺀 비표면 {n[2]}", fontsize=8.5, color=INK)
        ax.set_xlabel(f"열 (정면을 가운데로 옮긴 번호 {c0}–{c1 - 1}, 한 칸 = 0.352°)", fontsize=8, color=MUTED)
        ax.set_xticks(np.arange(0, c1 - c0, 10), [str(c0 + k) for k in range(0, c1 - c0, 10)])
        ax.set_ylabel("행 (고도각)", fontsize=8, color=MUTED)
        _style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#999999", lw=0.5) for c in (BLUE, ORANGE, "#b9c2ca", "#3d4650")]
    fig.legend(handles, ["남김: 거울 표면 귀환", "남김: 표면 아님", "뺌: 거울 표면 귀환", "뺌: 표면 아님(테두리 프레임 등)"],
               loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(HERE / "e5_filter_mask.png", dpi=200)
    plt.close(fig)


def _adopted(rs):
    """조건부 다중 시점에서 규칙을 처음 통과한 k의 복원 오차 [cm] 목록과 보류 수."""
    errs, held = [], 0
    for r in rs:
        p = next((p for p in r["prefix"] if p["passes"]), None)
        if p is None or not p["ray"]:
            held += 1
        else:
            errs.append(p["ray"]["err_after_median"] * 100)
    return errs, held


def results():
    files = (("4 m 배치", "beam_runs.json", "beam_runs_filt.json"),
             ("1.1 m 배치 (Shadow Boxing 배치)", "beam_runs_sb.json", "beam_runs_sb_filt.json"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (title, f0, f1) in zip(axes, files):
        for j, (f, name, c) in enumerate(((f0, "필터 없음", ORANGE), (f1, "테두리 빔 필터", GREEN))):
            runs = [r for r in json.loads((RES / f).read_text(encoding="utf-8"))["runs"]
                    if r["physics"] == "L3" and r["model"] == "B"]
            radii = sorted({r["R"] for r in runs})
            for i, R in enumerate(radii):
                errs, held = _adopted([r for r in runs if r["R"] == R])
                x = i + (j - 0.5) * 0.28
                if errs:
                    ax.scatter(np.full(len(errs), x), errs, s=10, color=c, alpha=0.35, linewidths=0, zorder=2)
                    ax.plot(x, np.median(errs), "o", ms=8, color=c, mec="white", mew=2, zorder=3)
                if held:
                    ax.text(x, 0.55, f"보류 {held}", ha="center", fontsize=6.5, color=c)
            ax.set_xticks(range(len(radii)), [f"{R:g} m" for R in radii])
        ax.axhline(5, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(-0.45, 5.5, "5 cm 성공 기준", ha="left", va="bottom", fontsize=7, color=MUTED)
        ax.set_yscale("log")
        ax.set_ylim(0.4, 60)
        ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.set_xlabel("거울 곡률반경 R", fontsize=8, color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        _style(ax)
    axes[0].set_ylabel("반사 오류점 복원 오차 중앙값 [cm]", fontsize=8, color=MUTED)
    h = [plt.Line2D([], [], ls="", marker="o", ms=8, color=c, mec="white", mew=2) for c in (ORANGE, GREEN)]
    lab = ["필터 없음", "테두리 빔 필터"]
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("빔 폭 있음(L3), 표면 귀환 모델 B: 규칙을 처음 통과한 시점 수의 구면으로 복원 (큰 점 = 중앙값, 작은 점 = 실행별)",
                 fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(HERE / "e5_filter_results.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    layouts()
    results()
    filter_mask()
    print("wrote e5_layouts.png, e5_filter_results.png, e5_filter_mask.png")
