"""Presentation figures from the phase 12r smoke-test files (NOT the main results).

Reads runs/phase12r/smoke1/ (gitignored local copy of the cluster smoke files) and writes
docs/phases/12r-supermimic/smoke-fig{1..5}.png. Figure 5 uses the T14 A100 timing-probe numbers
recorded in part2-results.md (job 59472); they are constants here because the probe wrote no local file.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SMOKE = "smoke test (S-mlp, 3000 iterations)"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#c2c2c2"
OUTCOMES = [("success", "successes", BLUE), ("collision", "collisions", ORANGE), ("timeout", "timeouts", AQUA)]
CKPTS = ["000000", "001000", "002000", "002999"]
RUNS = [("smoke1b-mlp-s0", "run 1 (smoke 1b)"), ("smoke3-mlp-s0", "run 2 (smoke 3, same seed)")]
# T14 A100 probe, S-mlp, seconds per round (part2-results.md, T14 table)
ROUND_S, IMAGINATION_S, LIDAR_S, CLEARANCE_S = 2.290, 1.220, 0.070, 0.795

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.dpi": 200,
})


def load_log(root, run):
    return [json.loads(line) for line in (root / "runs" / run / "log.jsonl").read_text().splitlines()]


SLIDES = False  # --slides: no title or subtitle inside the image, smaller canvas so the text reads larger
SLIDE_SCALE = 0.75


def finish(fig, title, subtitle, path, sub_y=0.915, slide_scale=None):
    if SLIDES:
        fig.set_size_inches(*(fig.get_size_inches() * (slide_scale or SLIDE_SCALE)))
        fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    else:
        fig.suptitle(title, x=0.02, y=0.99, ha="left", va="top", fontsize=14, fontweight="bold")
        fig.text(0.02, sub_y, subtitle, ha="left", va="top", fontsize=10, color=INK2)
        fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def fig1(root, out):
    """Share of training episodes by outcome, per 100-iteration window, both same-seed runs."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (run, label) in zip(axes, RUNS):
        log = load_log(root, run)
        it = np.array([r["iteration"] for r in log])
        ep = np.diff(np.array([r["episodes"] for r in log])[::10])
        x = it[::10][1:]
        for (name, key, color), dy in zip(OUTCOMES, (0, 4, 17)):
            share = 100 * np.diff(np.array([r[key] for r in log])[::10]) / ep
            ax.plot(x, share, color=color, label=name)
            ax.annotate(f"{name} {share[-1]:.1f}%", (x[-1], share[-1]), xytext=(6, dy),
                        textcoords="offset points", va="center", fontsize=10, color=INK)
        ax.set_title(label, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("training iteration")
        ax.set_xlim(0, 3000)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("share of finished training episodes, %")
    axes[0].legend(loc="center right", fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.89, top=0.78, bottom=0.13, wspace=0.42)
    finish(fig, "Training episodes shift from collisions to successes",
           f"{SMOKE} · episodes in the GPU simulator, counted per 100-iteration window · not the main results",
           out / "smoke-fig1.png")


def fig2(root, out):
    """World-model loss terms against iteration, run 1."""
    log = [r for r in load_log(root, RUNS[0][0]) if "Loss/state" in r]
    it = np.array([r["iteration"] for r in log])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].plot(it, [r["Loss/state"] for r in log], color=BLUE)
    axes[0].set_title("total state loss (Loss/state)", loc="left", fontsize=11, color=INK)
    terms = [("Loss/int_yaw", "yaw", BLUE), ("Loss/drpy", "roll-pitch-yaw rate", ORANGE),
             ("Loss/root_ori", "orientation", AQUA), ("Loss/root_pos", "position", YELLOW)]
    for key, name, color in terms:
        axes[1].plot(it, [r[key] for r in log], color=color, label=f"{name} ({key})")
    axes[1].set_title("four logged loss terms", loc="left", fontsize=11, color=INK)
    axes[1].legend(fontsize=9, loc="upper right")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel("training iteration")
        ax.set_xlim(0, 3000)
    axes[0].set_yticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
    axes[0].minorticks_off()
    axes[0].set_ylabel("loss (log scale)")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.13, wspace=0.18)
    finish(fig, "World-model loss during training",
           f"{SMOKE}, run 1 · values logged every 10 iterations · not the main results",
           out / "smoke-fig2.png")


def fig3(root, out):
    """Outcomes of the 50 scored courses at the four saved checkpoints, both same-seed runs."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (run, label) in zip(axes, RUNS):
        bottom = np.zeros(len(CKPTS))
        scores = [json.loads((root / "runs" / run / f"ckpt-{c}" / "score.json").read_text()) for c in CKPTS]
        for name, _, color in OUTCOMES:
            n = np.array([s["outcome"].count(name) for s in scores])
            ax.bar(range(len(CKPTS)), n, bottom=bottom, width=0.55, color=color, label=name,
                   edgecolor="white", linewidth=2)
            for i, v in enumerate(n):
                if v >= 4:
                    ax.text(i, bottom[i] + v / 2, str(v), ha="center", va="center", color="white",
                            fontsize=10, fontweight="bold")
            bottom += n
        for i, s in enumerate(scores):
            ax.text(i, 51.5, f"{np.mean(s['gp']):.2f}", ha="center", va="bottom", fontsize=10.5,
                    fontweight="bold")
        ax.text(-0.45, 56.5, "mean goal progress over the 50 courses:", ha="left", va="bottom", fontsize=9.5,
                color=INK2)
        ax.set_xticks(range(len(CKPTS)), [str(int(c)) for c in CKPTS])
        ax.set_xlabel("checkpoint (training iteration)")
        ax.set_title(label, loc="left", fontsize=11, color=INK, pad=40)
        ax.set_ylim(0, 50)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("courses (of 50)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.88, top=0.70, bottom=0.13, wspace=0.08)
    finish(fig, "Same seed, two runs: goal progress agrees, the success count does not",
           f"{SMOKE} · 50 courses scored in the GPU simulator at each saved checkpoint · not the main results",
           out / "smoke-fig3.png")


def fig4(root, out):
    """Launch gate: per-course goal progress, PyBullet against the GPU simulator."""
    gate = json.loads((root / "launch-gate" / "launch_gate.json").read_text())
    b, g = np.array(gate["bullet"]["gp"]), np.array(gate["gpusim"]["gp"])
    ob, og = gate["bullet"]["outcome"], gate["gpusim"]["outcome"]
    same = [i for i in range(len(b)) if b[i] > 0.999 and g[i] > 0.999 and ob[i] == og[i] == "success"]
    rest = sorted((i for i in range(len(b)) if i not in same), key=lambda i: -abs(b[i] - g[i]))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for row, i in enumerate(rest):
        y = len(rest) - 1 - row
        ax.plot([b[i], g[i]], [y, y], color=NEUTRAL, linewidth=2, zorder=1)
        ax.scatter(b[i], y, s=70, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3,
                   label="PyBullet" if row == 0 else None)
        ax.scatter(g[i], y, s=150, color=ORANGE, marker="D", edgecolor="white", linewidth=1.5, zorder=2,
                   label="GPU simulator" if row == 0 else None)
        ax.text(1.03, y, f"PyBullet {ob[i]} / GPU sim {og[i]}", va="center", fontsize=9.5,
                fontweight="bold" if ob[i] != og[i] else "normal")
    ax.set_yticks(range(len(rest)), [f"course {gate['courses'][i]}" for i in reversed(rest)])
    ax.set_xlim(0.25, 1.02)
    ax.set_ylim(-0.7, len(rest) - 0.3)
    ax.set_xlabel("goal progress on the course (1.0 = all goals reached)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=10)
    agree = sum(x == y for x, y in zip(ob, og))
    if not SLIDES:
        fig.text(0.02, 0.855,
                 f"Mean goal progress: PyBullet {b.mean():.4f}, GPU simulator {g.mean():.4f}; difference "
                 f"{abs(b.mean() - g.mean()):.4f} (limit {gate['gp_limit']}). Outcomes agree on {agree} of {len(b)} "
                 f"courses.\nNot drawn: {len(same)} courses where both simulators give success with goal progress 1.0. "
                 "Bold = outcomes differ.", ha="left", va="top", fontsize=10, color=INK)
    fig.subplots_adjust(left=0.13, right=0.74, top=0.74, bottom=0.11)
    finish(fig, "Launch gate: the trained policy flies almost the same in PyBullet as in the GPU simulator",
           f"{SMOKE}, run 1, checkpoint 2999 · {len(b)} courses flown in both simulators · not the main results",
           out / "smoke-fig4.png")


def fig5(out):
    """Wall-clock split of one policy round (T14 A100 timing probe, S-mlp)."""
    parts = [("clearance query", CLEARANCE_S, BLUE), ("lidar", LIDAR_S, ORANGE),
             ("other imagination", IMAGINATION_S - LIDAR_S - CLEARANCE_S, AQUA),
             ("rest of the round", ROUND_S - IMAGINATION_S, NEUTRAL)]
    fig, ax = plt.subplots(figsize=(11, 3.3))
    left = 0.0
    for name, sec, color in parts:
        ax.barh(0, sec, left=left, height=0.5, color=color, edgecolor="white", linewidth=2)
        if SLIDES and name == "other imagination":  # one line is wider than its bar segment once the title is gone
            name = "other\nimagination"
        label = f"{name}\n{sec:.3f} s ({100 * sec / ROUND_S:.1f}%)"
        if sec > 0.2:
            ax.text(left + sec / 2, 0, label, ha="center", va="center", fontsize=10,
                    color=INK if color == NEUTRAL else "white", fontweight="bold")
        else:
            ax.annotate(label, (left + sec / 2, 0.25), xytext=(0, 14), textcoords="offset points", ha="center",
                        va="bottom", fontsize=10, arrowprops={"arrowstyle": "-", "color": AXIS})
        left += sec
    ax.plot([0, IMAGINATION_S], [-0.36, -0.36], color=INK2, linewidth=1.5)
    ax.text(IMAGINATION_S / 2, -0.42, f"imagination {IMAGINATION_S:.3f} s", ha="center", va="top", fontsize=10,
            color=INK2)
    ax.set_xlim(0, ROUND_S)
    ax.set_ylim(-0.75, 0.75)
    ax.set_yticks([])
    ax.set_xlabel(f"seconds in one round (total {ROUND_S:.3f} s)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.74, bottom=0.2)
    finish(fig, "Where one training round spends its time",
           "S-mlp, timing probe on one A100 (job 59472), before the smoke tests · not the main results",
           out / "smoke-fig5.png", sub_y=0.87, slide_scale=1.0)  # in-bar labels need the full width


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/phase12r/smoke1"))
    parser.add_argument("--out", type=Path, default=Path("docs/phases/12r-supermimic"))
    parser.add_argument("--slides", action="store_true",
                        help="slide variant: no title or subtitle inside the image")
    args = parser.parse_args()
    global SLIDES
    SLIDES = args.slides
    fig1(args.root, args.out)
    fig2(args.root, args.out)
    fig3(args.root, args.out)
    fig4(args.root, args.out)
    fig5(args.out)


if __name__ == "__main__":
    main()
