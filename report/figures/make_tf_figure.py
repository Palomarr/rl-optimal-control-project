"""Phases 06 to 11: why the transformer world model flew worse than the GRU (one figure, two panels).

Run from the repository root:  python report/figures/make_tf_figure.py
Reads only recorded results. Nothing is simulated or re-flown here.
  Left panel:  docs/phases/06-transformer-world-model/artifacts/score.json
               ("successes" = arm B successes of 75 per seed; "r7_rows" = best validation loss per checkpoint).
  Right panel: docs/phases/08-replication-seeds-pcal/artifacts/score.json  ("counts", courses 1380000-1380149)
               docs/phases/09-pcal-fix/artifacts/score.json                ("counts", courses 1390000-1390149)
               docs/phases/11-ens-fallback/artifacts/score.json            ("counts", courses 1410000-1410149)
The three course sets are different, so the right panel keeps them in three labelled groups.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DOCS = Path("docs/phases")
OUT = Path("report/figures")

COLORS = {"success": "#0072B2", "collision": "#D55E00", "timeout": "#E69F00"}
INK, MUTED, GRID = "#1F2933", "#52606D", "#E4E7EB"
TF = "#8A63B8"  # transformer markers in the left panel (not an outcome colour)

plt.rcParams.update({
    "font.size": 13, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
})

# Copied from docs/phases/07-transformer-diagnosis/results.md, "## 3. Stage O", table row
# "O5 tracking (Q6)": Spearman rho of best_val_loss against phase 06 arm B successes, nine checkpoints.
RHO_VAL_LOSS = -0.42


def load(phase_dir):
    return json.loads((DOCS / phase_dir / "artifacts/score.json").read_text())


def sct(row):
    """(success, collision, timeout) from one counts row; the three phases use three key spellings."""
    for keys in (("success", "collision", "timeout"), ("success", "collisions", "timeouts"), ("S", "C", "T")):
        if all(k in row for k in keys):
            out = tuple(int(row[k]) for k in keys)
            assert sum(out) == 150, row
            return out
    raise KeyError(sorted(row))


def panel_loss(ax):
    p06 = load("06-transformer-world-model")
    succ = p06["successes"]
    rows = p06["r7_rows"]
    gru_val = {r["seed"]: r["gru_val"] for r in rows}
    pts = {"GRU": [(gru_val[s], succ["gru-B"][s]) for s in (0, 1, 2)]}
    for model in ("tf-small", "tf-large"):
        val = {r["seed"]: r["tf_val"] for r in rows if r["model"] == model}
        pts[model] = [(val[s], succ[f"{model}-B"][s]) for s in (0, 1, 2)]
    ratios = [r["ratio"] for r in rows]
    assert 0.96 < min(ratios) and max(ratios) < 1.04, ratios  # "within 4 % of the GRU's"

    style = {"GRU": {"marker": "o", "color": INK}, "tf-small": {"marker": "s", "color": TF},
             "tf-large": {"marker": "D", "color": TF, "mfc": "white", "mew": 2}}
    names = {"GRU": "GRU", "tf-small": "Small transformer", "tf-large": "Large transformer"}
    for model, xy in pts.items():
        ax.plot([p[0] for p in xy], [p[1] for p in xy], linestyle="none", markersize=9, label=names[model],
                **style[model])
        for x, y in xy:
            left_side = (model, y) == ("tf-small", 55)  # keeps this label clear of the neighbouring marker
            ax.annotate(str(y), (x, y), textcoords="offset points", xytext=(-9 if left_side else 9, -4),
                        ha="right" if left_side else "left", fontsize=10.5, color=INK)
    ax.set_xlim(0.3635, 0.3822)
    ax.set_xticks([0.365, 0.370, 0.375, 0.380])
    ax.set_ylim(0, 78)
    ax.set_yticks([0, 25, 50, 75])
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("Validation loss (prediction error on held-out data)", fontsize=11.5)
    ax.set_ylabel("Successful flights of 75", fontsize=11.5)
    ax.set_title("Validation loss does not predict flight", loc="left", fontsize=12.5, fontweight="bold", pad=28)
    ax.text(0, 1.035, f"All losses within 4 % of the GRU's; rank correlation with successes {RHO_VAL_LOSS:+.2f}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, color=MUTED)
    ax.legend(loc="lower left", frameon=False, fontsize=10.5, handletextpad=0.3, borderaxespad=0.2)
    return pts


def panel_failures(ax):
    c08 = load("08-replication-seeds-pcal")["counts"]
    c09 = load("09-pcal-fix")["counts"]
    c11 = load("11-ens-fallback")["counts"]

    def seeds(counts, name, n):
        return [sct(counts[name][str(s)]) for s in range(n)]

    def named(counts, names):
        return [sct(counts[n]) for n in names]

    groups = [
        ("Courses 1380000 to 1380149 (phase 08)", [
            ("GRU (3 seeds)", seeds(c08, "gru-B", 3)),
            ("Small transformer (6 seeds)", seeds(c08, "tf-small", 6)),
            ("+ rollout fix (r22)", seeds(c08, "tf-small-r22", 6)),
            ("+ risk recalibrated (pcal)", seeds(c08, "tf-small-pcal", 6)),
        ]),
        ("Courses 1390000 to 1390149 (phase 09)", [
            ("GRU (3 seeds)", seeds(c09, "gru-B", 3)),
            ("Small transformer (6 seeds)", seeds(c09, "tf-small", 6)),
            ("+ pcal", seeds(c09, "tf-small-pcal", 6)),
            ("+ pcal, flatter slope (arm R)", seeds(c09, "tf-small-pcalr", 6)),
        ]),
        ("Courses 1410000 to 1410149 (phase 11)", [
            ("GRU (3 seeds)", named(c11, [f"gru-B-seed{s}" for s in (0, 1, 2)])),
            ("2 ensembles of 3, all must agree", named(c11, ["ens-a-AND", "ens-c-AND"])),
            ("Same, one member is enough", named(c11, ["ens-a-KSEL", "ens-c-KSEL"])),
        ]),
    ]

    printed, yticks, ylabels = {}, [], []
    y = 0.0
    for header, bars in groups:
        ax.text(0, y - 0.08, header, fontsize=10.5, fontweight="bold", color=INK, ha="left", va="center")
        y += 0.85
        for name, flights in bars:
            n = len(flights)
            col = sum(f[1] for f in flights) / n
            tim = sum(f[2] for f in flights) / n
            printed[(header, name)] = {"n": n, "collision": round(col, 1), "timeout": round(tim, 1),
                                       "failed_per_flight": [f[1] + f[2] for f in flights]}
            ax.barh(y, col, color=COLORS["collision"], edgecolor="white", linewidth=1.5, height=0.62)
            ax.barh(y, tim, left=col, color=COLORS["timeout"], edgecolor="white", linewidth=1.5, height=0.62)
            if col >= 7:
                ax.text(col / 2, y, f"{col:.1f}", ha="center", va="center", color="white", fontsize=9.5,
                        fontweight="bold")
            if tim >= 7:
                ax.text(col + tim / 2, y, f"{tim:.1f}", ha="center", va="center", color=INK, fontsize=9.5,
                        fontweight="bold")
            ax.text(col + tim + 1.2, y, f"{col + tim:.1f}", ha="left", va="center", color=INK, fontsize=10)
            ax.plot([f[1] + f[2] for f in flights], [y + 0.42] * n, linestyle="none", marker="o", markersize=3.6,
                    mfc="white", mec=MUTED, mew=0.9, clip_on=False, zorder=3)
            yticks.append(y)
            ylabels.append(name)
            y += 1.0
        y += 0.35
    ax.set_ylim(y - 0.45, -0.6)
    ax.set_yticks(yticks, ylabels, fontsize=10)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("Failed flights of 150 (bar = mean over flights)", fontsize=11.5)
    ax.set_title("Failures by type, three course sets", loc="left", fontsize=12.5,
                 fontweight="bold", pad=28)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS["collision"]),
               plt.Rectangle((0, 0), 1, 1, color=COLORS["timeout"]),
               Line2D([], [], linestyle="none", marker="o", markersize=4.5, mfc="white", mec=MUTED, mew=0.9)]
    ax.legend(handles, ["Collision", "Timeout (no crash, out of time)", "One flight"],
              loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, frameon=False, fontsize=9.5,
              handlelength=1.2, columnspacing=1.4, handletextpad=0.5, borderaxespad=0.1)
    return printed


def main():
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1, 1.3]})
    left = panel_loss(ax_l)
    right = panel_failures(ax_r)
    fig.suptitle("Transformer gap, cause not found: fixes trade collisions for timeouts or depend on the seed",
                 x=0.01, ha="left", fontsize=14.5, fontweight="bold")
    fig.text(0.01, 0.905,
             "Planner with a route subgoal (arm B), one flight per model and seed. Left: 75 courses, 3 seeds each "
             "(phase 06). Right: three different sets of 150 new courses.",
             ha="left", va="center", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=1.5)
    fig.savefig(OUT / "p06_11_transformer_gap.png")
    plt.close(fig)
    for model, xy in left.items():
        print("left", model, [(round(x, 4), y) for x, y in xy])
    for key, row in right.items():
        print("right", key, row)


if __name__ == "__main__":
    main()
