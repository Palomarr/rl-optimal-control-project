"""Plot PPO training reward against transitions, one line per training log."""

import argparse
import re
import sys
from pathlib import Path

NUMBER = r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
REWARD = re.compile(r"^\|\s*ep_rew_mean\s*\|\s*" + NUMBER + r"\s*\|\s*$", re.M)
STEPS = re.compile(r"^\|\s*total_timesteps\s*\|\s*" + NUMBER + r"\s*\|\s*$", re.M)


def curve(text):
    """(transitions, mean episode reward) for every logged table that has both."""
    points = []
    for table in re.split(r"^-{10,}\s*$", text, flags=re.M):
        reward, steps = REWARD.search(table), STEPS.search(table)
        if reward and steps:
            points.append((int(float(steps.group(1))), float(reward.group(1))))
    return points


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", action="append", required=True, metavar="LABEL=FILE")
    parser.add_argument("--mark", type=int, default=None, help="draw a vertical line at this many transitions")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    curves = []
    for item in args.log:
        label, _, path = item.partition("=")
        points = curve(Path(path).read_text())
        if not points:
            parser.error(f"no reward rows in {path}")
        curves.append((label, points))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    for label, points in curves:
        axis.plot([p[0] for p in points], [p[1] for p in points], label=label, linewidth=1.2)
    if args.mark is not None:
        axis.axvline(args.mark, color="0.4", linestyle="--", linewidth=1, label=f"{args.mark:,} transitions")
    axis.set_xlabel("training transitions")
    axis.set_ylabel("mean episode reward (training courses)")
    axis.set_title("PPO on challenge courses: training reward")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output, dpi=150)
    plt.close(figure)
    return 0


if __name__ == "__main__":
    sys.exit(main())
