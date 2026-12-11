"""Phase 12r key-result figures for the report and the slides.

Run from the repository root:  python report/figures/make_p12r_figures.py
Reads runs/phase12r/part2-small/ (final/FINAL.json, select/*.json, final14/followup-rows.json). Nothing is simulated or re-flown here.
The diagnostic table (figure 3) is copied from docs/phases/12r-supermimic/part2-results.md,
"### Variant N diagnostic: reading" (job 63788).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("runs/phase12r/part2-small")
OUT = Path("report/figures")
PARKED_GP = 0.90  # same rule as scripts/p12r/final_part2.py: a timeout at or above this goal progress is "parked"

KINDS = ("success", "parked", "collision", "other_timeout")
NAMES = {"success": "Success", "parked": "Parked (timeout at 0.90 goal progress or more)",
         "collision": "Collision", "other_timeout": "Other timeout"}
COLORS = {"success": "#0072B2", "parked": "#E69F00", "collision": "#D55E00", "other_timeout": "#8A63B8"}
INK, MUTED, GRID = "#1F2933", "#52606D", "#E4E7EB"

plt.rcParams.update({
    "font.size": 13, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
})


def tally(outcomes, gps):
    c = dict.fromkeys(KINDS, 0)
    for o, g in zip(outcomes, gps, strict=True):
        if o == "timeout":
            c["parked" if g >= PARKED_GP else "other_timeout"] += 1
        elif o in ("success", "collision"):
            c[o] += 1
        else:
            raise ValueError(f"unknown outcome {o!r}")
    return c


def legend(fig, kinds=KINDS):
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in kinds]
    fig.legend(handles, [NAMES[k] for k in kinds], loc="upper left", bbox_to_anchor=(0.01, 0.9),
               ncol=len(kinds), frameon=False, fontsize=11.5, handlelength=1.2, columnspacing=1.6)


def fig_final():
    rows = json.loads((ROOT / "final/FINAL.json").read_text())["rows"]
    bars = [("S-mlp, final checkpoint", "S-mlp", "final"), ("S-mlp, best on validation", "S-mlp", "best_on_c"),
            ("S-gru, final checkpoint", "S-gru", "final"), ("S-gru, best on validation", "S-gru", "best_on_c"),
            ("P-gpu (PPO, GPU simulator)", "P-gpu", "final"), ("P-sim (PPO, PyBullet)", "P-sim", "final")]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    printed = {}
    for i, (name, arm, pick) in enumerate(bars):
        sel = [r for r in rows if (r["arm"], r["pick"], r["sim"]) == (arm, pick, "pybullet")]
        assert len(sel) == 3, (arm, pick, len(sel))
        tot = dict.fromkeys(KINDS, 0)
        for r in sel:
            for k, v in tally(r["outcomes"], r["gps"]).items():
                tot[k] += v
        assert sum(tot.values()) == 450, tot
        printed[name] = tot
        left = 0
        for k in KINDS:
            ax.barh(i, tot[k], left=left, color=COLORS[k], edgecolor="white", linewidth=2, height=0.62)
            if tot[k] >= 22:
                ax.text(left + tot[k] / 2, i, str(tot[k]), ha="center", va="center", color="white",
                        fontsize=12, fontweight="bold")
            left += tot[k]
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, 450)
    ax.set_xticks([0, 150, 300, 450])
    ax.set_xlabel("Flights of 450 (150 fresh courses, 3 seeds, flown once in PyBullet)")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    fig.suptitle("Final test: the SuperMimic arms park at the last checkpoint; PPO finishes",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(OUT / "p12r_final_outcomes.png")
    plt.close(fig)
    return printed


def fig_selection():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), sharey=True)
    printed = {}
    for ax, (arm, stem) in zip(axes, (("S-mlp", "mlp"), ("S-gru", "gru"))):
        per_seed = []
        for s in (0, 1, 2):
            sel = json.loads((ROOT / f"select/{stem}-s{s}.json").read_text())
            its = [r["iteration"] for r in sel["rows"]]
            ts = [tally(r["outcomes"], r["gps"]) for r in sel["rows"]]
            assert all(sum(t.values()) == 50 for t in ts)
            per_seed.append((its, ts))
        its = per_seed[0][0]
        assert all(p[0] == its for p in per_seed)
        x = [i / 1000 for i in its]
        for k in ("success", "parked"):
            for _, ts in per_seed:
                ax.plot(x, [t[k] for t in ts], color=COLORS[k], linewidth=1, alpha=0.35)
            mean = [sum(p[1][j][k] for p in per_seed) / 3 for j in range(len(its))]
            ax.plot(x, mean, color=COLORS[k], linewidth=2.6)
            printed[(arm, k)] = [round(m, 1) for m in mean]
        ax.set_title(arm, loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel("Training iteration (thousands)")
        ax.set_ylim(0, 50)
        ax.set_yticks([0, 10, 20, 30, 40, 50])
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Flights of 50 validation courses (PyBullet)")
    fig.suptitle("During training: parking dominates and successes do not hold",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    legend(fig, ("success", "parked"))
    fig.text(0.99, 0.845, "thick line = mean of 3 seeds, thin lines = seeds", ha="right", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(OUT / "p12r_selection_curves.png")
    plt.close(fig)
    return printed


def fig_diagnostic():
    # save: (success, collision, timeout, parked), GPU simulator, 50 score courses; from part2-results.md
    saves = [3000, 4000, 5000, 6000, 7000, 8000]
    diag = [(50, 0, 0, 0), (50, 0, 0, 0), (50, 0, 0, 0), (50, 0, 0, 0), (49, 0, 1, 1), (50, 0, 0, 0)]
    ctrl = [(30, 0, 20, 19), (19, 0, 31, 28), (27, 1, 22, 19), (33, 1, 16, 16), (21, 0, 29, 13), (9, 0, 41, 40)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), sharey=True)
    for ax, title, data in ((axes[0], "S-mlp, seed 0 (control)", ctrl),
                            (axes[1], "Success term removed, seed 0", diag)):
        for j, (succ, coll, tout, parked) in enumerate(data):
            assert succ + coll + tout == 50 and parked <= tout
            parts = {"success": succ, "parked": parked, "collision": coll, "other_timeout": tout - parked}
            bottom = 0
            for k in KINDS:
                ax.bar(j, parts[k], bottom=bottom, color=COLORS[k], edgecolor="white", linewidth=2, width=0.66)
                if parts[k] >= 6:
                    ax.text(j, bottom + parts[k] / 2, str(parts[k]), ha="center", va="center", color="white",
                            fontsize=11.5, fontweight="bold")
                bottom += parts[k]
        ax.set_xticks(range(len(saves)), [f"{s // 1000}k" for s in saves])
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel("Checkpoint (training iteration)")
        ax.set_ylim(0, 50)
        ax.set_yticks([0, 10, 20, 30, 40, 50])
        ax.tick_params(axis="x", length=0, labelcolor=INK)
    axes[0].set_ylabel("Flights of 50 courses (GPU simulator)")
    fig.suptitle("Diagnostic: removing the soft success term removes parking (first 8,000 iterations)",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    legend(fig)
    fig.text(0.99, 0.02, "Last checkpoint: 7,999 (diagnostic), 8,000 (control). One seed; not a test result.",
             ha="right", color=MUTED, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.86))
    fig.savefig(OUT / "p12r_diagnostic_nosucc.png")
    plt.close(fig)


def fig_speed():
    """Goal progress on the 50 validation courses (GPU simulator) against transitions and against wall-clock."""
    import statistics
    import sys
    sys.path.insert(0, "scripts/p12r")
    import final_part2 as fp  # the curves and the crossing rule of the registered prediction 3

    runs, seeds, thr = ROOT / "runs", (0, 1, 2), 0.90
    curves = {"S-mlp": [fp.s_curve(runs / f"mlp-s{s}") for s in seeds],
              "S-gru": [fp.s_curve(runs / f"gru-s{s}") for s in seeds]}
    grid = sorted({r["transitions"] for c in curves["S-mlp"] for r in c})

    def p_rows(run):  # the local copy has no training.json; a P-gpu save is named by its transition count
        return fp.ordered([{"label": d.name, "transitions": int(d.name[5:]), "wall_s": None,
                            "gp": json.loads((d / "score.json").read_text())["gp_mean"]}
                           for d in sorted(run.iterdir()) if fp.P_CKPT.fullmatch(d.name)])

    curves["P-gpu"] = [fp.align(fp.merge(p_rows(runs / f"ppo-s{s}"), p_rows(runs / f"ppo-snap-s{s}")), grid)
                       for s in seeds]
    recorded = json.loads((ROOT / "final/part2.json").read_text())["p3"]["0.9"]  # the tool's own crossings
    colors = {"S-mlp": "#0072B2", "S-gru": "#009E73", "P-gpu": "#D55E00"}
    labels = {"S-mlp": "S-mlp (SuperMimic, MLP model)", "S-gru": "S-gru (SuperMimic, GRU model)",
              "P-gpu": "P-gpu (PPO, same simulator)"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": (1.55, 1)})
    printed = {}
    ax = axes[0]
    for arm, cs in curves.items():
        hits = []
        for c, rec in zip(cs, recorded["runs"][arm], strict=True):
            ax.plot([r["transitions"] for r in c], [r["gp"] for r in c], color=colors[arm], lw=1.3, alpha=0.75)
            hit = fp.transitions_to(c, thr)
            assert hit["crossed"] and hit["transitions"] == rec["transitions"], (arm, hit, rec)
            hits.append(hit["transitions"])
            ax.plot(hit["transitions"], c[hit["index"]]["gp"], "o", color=colors[arm], ms=6.5, mec="white", mew=1.0,
                    zorder=5)
        printed[(arm, "transitions")] = statistics.median(hits)
        assert printed[(arm, "transitions")] == recorded["median"][arm], arm
        ax.plot(printed[(arm, "transitions")], thr, marker="v", color=colors[arm], ms=13, mec=INK, mew=1.0, zorder=6)
    ax.axhline(thr, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("Simulator transitions, log scale (first 20 M of 307 M)")
    ax.set_ylabel("Mean goal progress")
    ax.set_ylim(0.0, 1.02)
    ax.set_xlim(3e5, 2e7)  # the crossings; the runs go on to 307 M transitions
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax = axes[1]  # wall-clock at each seed's crossing, as recorded by the tool (part2.json)
    for i, arm in enumerate(curves):
        walls = [r["wall_s"] for r in recorded["runs"][arm]]
        printed[(arm, "wall_s")] = statistics.median(walls)
        ax.plot(walls, [i] * 3, "o", color=colors[arm], ms=8, mec="white", mew=1.0, zorder=5)
        ax.plot(printed[(arm, "wall_s")], i, marker="v", color=colors[arm], ms=13, mec=INK, mew=1.0, zorder=6)
        ax.text(printed[(arm, "wall_s")], i - 0.28, f"{printed[(arm, 'wall_s')]:.0f} s", ha="center", fontsize=11.5,
                color=INK)
    ax.set_yticks(range(3), list(curves))
    ax.set_ylim(2.5, -0.6)
    ax.set_xscale("log")
    ax.set_xlim(300, 2500)
    ax.set_xticks([400, 600, 1000, 1600], ["400", "600", "1000", "1600"])
    ax.minorticks_off()
    ax.set_xlabel("Wall-clock to 0.90 (s, one A100, log scale)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    med = printed
    axes[0].set_title("Per transition: S-mlp reaches 0.90 in half of PPO's\n"
                      f"({med['S-mlp', 'transitions'] / 1e6:.2f} M against {med['P-gpu', 'transitions'] / 1e6:.2f} M, medians)",
                      fontsize=12.5, loc="left", color=INK)
    axes[1].set_title("Per second: PPO is there first\n"
                      f"({med['P-gpu', 'wall_s']:.0f} s against {med['S-mlp', 'wall_s']:.0f} s, medians)",
                      fontsize=12.5, loc="left", color=INK)
    handles = [plt.Line2D([], [], color=colors[a], lw=2.2) for a in curves]
    handles += [plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=6.5, mec="white"),
                plt.Line2D([], [], color=MUTED, marker="v", ls="", ms=10, mec=INK)]
    fig.legend(handles, [labels[a] for a in curves] + ["a seed reaches 0.90 and holds it", "median of the three seeds"],
               loc="lower center", ncol=3, frameon=False, fontsize=11, columnspacing=1.8)
    fig.suptitle("Speed to 0.90 goal progress: fewer transitions, not less time", x=0.01, ha="left",
                 fontsize=16, fontweight="bold")
    fig.text(0.01, 0.905, "One line per seed, 50 validation courses in the GPU simulator. Goal progress is not success: "
             "most S flights at these checkpoints park near the last goal.", fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, 0.11, 1, 0.89))
    fig.savefig(OUT / "p12r_speed_to_goal_progress.png")
    plt.close(fig)
    print("speed", {f"{a} {k}": round(v, 1) for (a, k), v in printed.items()})


def fig_followup():
    """Follow-up test (span 1440000-1440149). Reads the transcribed tallies, see the file's own note."""
    rows = json.loads((ROOT / "final14/followup-rows.json").read_text())["rows"]
    bars = [("S-mlp-nosucc (fix), final checkpoint", "S-mlp-nosucc", "final"),
            ("S-mlp-nosucc (fix), best on validation", "S-mlp-nosucc", "best_on_c"),
            ("S-mlp (control), final checkpoint", "S-mlp", "final"),
            ("S-mlp (control), best on validation", "S-mlp", "best_on_c"),
            ("P-gpu (PPO, GPU simulator)", "P-gpu", "final"), ("P-sim (PPO, PyBullet)", "P-sim", "final")]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    printed = {}
    for i, (name, arm, pick) in enumerate(bars):
        sel = [r for r in rows if (r["arm"], r["pick"], r["sim"]) == (arm, pick, "pybullet")]
        assert len(sel) == 3, (arm, pick, len(sel))
        tot = {k: sum(r[k] for r in sel) for k in KINDS}
        assert sum(tot.values()) == 450, tot
        printed[name] = tot
        left = 0
        for k in KINDS:
            ax.barh(i, tot[k], left=left, color=COLORS[k], edgecolor="white", linewidth=2, height=0.62)
            if tot[k] >= 22:
                ax.text(left + tot[k] / 2, i, str(tot[k]), ha="center", va="center", color="white",
                        fontsize=12, fontweight="bold")
            left += tot[k]
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, 450)
    ax.set_xticks([0, 150, 300, 450])
    ax.set_xlabel("Flights of 450 (150 new courses, 3 seeds, flown once in PyBullet)")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    fig.suptitle("Follow-up test: with the success term removed the policy finishes; the control parks again",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(OUT / "p12r_followup_outcomes.png")
    plt.close(fig)
    return printed


if __name__ == "__main__":
    for name, tot in fig_final().items():
        print(f"{name:32s} {tot}")
    for key, mean in fig_selection().items():
        print(key, "first/max/last", mean[0], max(mean), mean[-1])
    fig_diagnostic()
    fig_speed()
    for name, tot in fig_followup().items():
        print(f"{name:40s} {tot}")
    print("wrote 5 figures to", OUT)
