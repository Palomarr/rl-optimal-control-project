"""Build the world-v2 matrix table, seed aggregates, and the W5 shortlist."""

import argparse
import json
import re
from pathlib import Path

from dreamnav.config import save_json

SETS = ("val-sparse-v2", "val-challenge-v2")


def skill(forecast, horizon=10):
    entry = forecast["horizons"][str(horizon)]
    if entry["lidar_rmse"] is None or entry["persistence_lidar_rmse"] is None:
        return None
    if entry["persistence_lidar_rmse"] == 0:
        return None
    return 1 - entry["lidar_rmse"] / entry["persistence_lidar_rmse"]


def read_matrix(root):
    root = Path(root)
    rows = []
    for name_dir in root.iterdir():
        if not name_dir.is_dir():
            continue
        name = name_dir.name
        match = re.fullmatch(r"(.+)-lead(\d+)", name)
        if match:
            config, lead = match.group(1), int(match.group(2))
        else:
            config, lead = name, None
        for run_dir in sorted(name_dir.iterdir()):
            seed_match = re.fullmatch(r"seed(\d+)", run_dir.name)
            if not run_dir.is_dir() or not seed_match:
                continue
            seed = int(seed_match.group(1))
            paths = [
                run_dir / "training.json",
                run_dir / "forecast-val-sparse-v2/forecast.json",
                run_dir / "forecast-val-challenge-v2/forecast.json",
                run_dir / "forecast-val-mpc/forecast.json",
            ]
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(str(path))
            training = json.loads(paths[0].read_text())
            forecasts = {label: json.loads((run_dir / f"forecast-{label}/forecast.json").read_text())
                         for label in ("val-sparse-v2", "val-challenge-v2", "val-mpc")}
            rows.append({
                "name": name,
                "config": config,
                "lead": lead,
                "seed": seed,
                "skill": {s: skill(forecasts[s]) for s in SETS},
                "brier": forecasts["val-mpc"]["calibrated"]["one_step_collision_all_transitions"]["brier_score"],
                "positive_weight": training["positive_weight"],
                "best_epoch": training.get("best_epoch"),
                "train_transitions": training["train_transitions"],
                "val_base_loss": training["best_val_base_loss"] if "best_val_base_loss" in training
                                 else training["best_val_loss"],
            })
    return sorted(rows, key=lambda r: (r["name"], r["seed"]))


def _stats(values):
    return {"mean": sum(values) / len(values), "min": min(values), "max": max(values)}


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["name"], []).append(row)
    table = []
    for name, group in groups.items():
        table.append({
            "name": name,
            "config": group[0]["config"],
            "lead": group[0]["lead"],
            "seeds": [r["seed"] for r in group],
            "skill": {s: _stats([r["skill"][s] for r in group]) for s in SETS},
            "brier": _stats([r["brier"] for r in group]),
            "positive_weights": [r["positive_weight"] for r in group],
            "val_base_loss": _stats([r["val_base_loss"] for r in group]),
        })
    return table


def shortlist(table):
    candidates = [r for r in table if r["lead"] is None and r["name"] != "mixed-200k"]
    best_skill = {s: max(r["skill"][s]["mean"] for r in candidates) for s in SETS}
    excluded = []
    out = []
    for row in candidates:
        fails = False
        for s in SETS:
            mean = row["skill"][s]["mean"]
            below = best_skill[s] - mean
            if below > 0.03:
                excluded.append({"name": row["name"], "set": s, "skill": mean, "below_best": below})
                fails = True
        if not fails:
            out.append(row)
    ranked_rows = sorted(out, key=lambda r: (r["brier"]["mean"], r["name"]))
    ranked = [r["name"] for r in ranked_rows]
    positive_weights = sorted({w for r in table for w in r["positive_weights"]})
    return {
        "best_skill": best_skill,
        "excluded": excluded,
        "ranked": ranked,
        "shortlist": ranked[:2],
        "positive_weight_same": len(positive_weights) == 1,
        "positive_weights": positive_weights,
    }


def _stat_text(values, decimals):
    return f"{values['mean']:.{decimals}f} ({values['min']:.{decimals}f} to {values['max']:.{decimals}f})"


def markdown(table, chosen):
    lines = [
        "| name | seeds | skill val-sparse-v2 | skill val-challenge-v2 | Brier | val loss without lead term | shortlist |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in table:
        mark = "yes" if row["name"] in chosen["shortlist"] else ""
        lines.append(
            f"| {row['name']} | {len(row['seeds'])} | "
            f"{_stat_text(row['skill']['val-sparse-v2'], 3)} | "
            f"{_stat_text(row['skill']['val-challenge-v2'], 3)} | "
            f"{_stat_text(row['brier'], 4)} | "
            f"{_stat_text(row['val_base_loss'], 3)} | {mark} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs/world-v2-matrix")
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown", default=None)
    args = parser.parse_args(argv)
    table = aggregate(read_matrix(args.root))
    chosen = shortlist(table)
    save_json(args.output, {"table": table, "shortlist": chosen})
    if args.markdown is not None:
        text = markdown(table, chosen)
        path = Path(args.markdown)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
