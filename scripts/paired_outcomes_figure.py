"""Stacked outcome counts of each arm beside the baseline, from a nav_compare.py output."""

import argparse
import json
import sys
from pathlib import Path

OUTCOMES = ("success", "collision", "timeout")
COLOURS = {"success": "#2a9d8f", "collision": "#d1495b", "timeout": "#8d99ae"}


def counts(pair, side):
    """Outcome counts of one side of a pair; cells are (both, first only, second only, neither)."""
    index = 1 if side == "first" else 2
    return {outcome: pair[outcome]["cells"][0] + pair[outcome]["cells"][index] for outcome in OUTCOMES}


def panels(comparison, baseline):
    """One (arm, baseline counts, arm counts, lost, gained) tuple per pair that starts at the baseline."""
    rows = []
    for pair in comparison["pairs"]:
        if pair["first"] != baseline:
            continue
        cells = pair["success"]["cells"]
        rows.append((pair["second"], counts(pair, "first"), counts(pair, "second"), cells[1], cells[2]))
    if not rows:
        raise ValueError(f"No pair starts at {baseline}.")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, required=True)
    parser.add_argument("--baseline", default="A")
    parser.add_argument("--labels", nargs="*", default=[], metavar="NAME=LABEL")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        print(f"{args.output} already exists; choose another output path.", file=sys.stderr)
        return 2
    labels = dict(item.split("=", 1) for item in args.labels)
    rows = panels(json.loads(args.compare.read_text()), args.baseline)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, len(rows), figsize=(3.6 * len(rows), 4.2), sharey=True, squeeze=False)
    for axis, (arm, first, second, lost, gained) in zip(axes[0], rows):
        total = sum(first.values())
        for position, tally in enumerate((first, second)):
            bottom = 0
            for outcome in OUTCOMES:
                axis.bar(position, tally[outcome], bottom=bottom, color=COLOURS[outcome], width=0.6,
                         label=outcome if position == 0 else None)
                if tally[outcome]:
                    axis.text(position, bottom + tally[outcome] / 2, str(tally[outcome]), ha="center", va="center",
                              color="white", fontsize=10)
                bottom += tally[outcome]
        axis.set_xticks([0, 1], [labels.get(args.baseline, args.baseline), labels.get(arm, arm)])
        axis.set_ylim(0, total)
        axis.set_title(f"{arm} against {args.baseline}\ngained {gained} courses, lost {lost}", fontsize=10)
    axes[0][0].set_ylabel(f"courses (of {total})")
    axes[0][0].legend(loc="upper left", fontsize=8)
    figure.tight_layout()
    figure.savefig(args.output, dpi=150)
    return 0


if __name__ == "__main__":
    sys.exit(main())
