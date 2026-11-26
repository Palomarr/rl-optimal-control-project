"""Aggregate per-run forecast results into a world matrix.

Reads a run tree laid out as

    ROOT/<config>/seed<k>/training.json
    ROOT/<config>/seed<k>/forecast-<test>/forecast.json        (test in {"base", "challenge"})
    ROOT/shipped/forecast-<test>/forecast.json                 (no seed level, no training.json)

Directories whose name starts with "_" are ignored. Writes OUTPUT/matrix.json
(keys: cells, collision, training, summary, predictions) plus val_loss.png,
skill_base.png and skill_challenge.png.
"""

import json
import sys
from pathlib import Path

import numpy as np

HORIZONS = (1, 5, 10, 20)
TESTS = ("base", "challenge")
IN_DOMAIN = {
    "base": ("base",),
    "base-half": ("base",),
    "challenge": ("challenge",),
    "challenge-half": ("challenge",),
    "mixed": ("base", "challenge"),
}
SPECIALISTS = {"base": ("base", "base-half"), "challenge": ("challenge", "challenge-half")}


def skill(model_rmse, persistence_rmse):
    """Skill relative to persistence: 1 - model/persistence (None when undefined)."""
    if model_rmse is None or persistence_rmse is None or persistence_rmse == 0:
        return None
    return 1.0 - model_rmse / persistence_rmse


def _read_json(path):
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _configs(root):
    return sorted(
        entry.name for entry in root.iterdir()
        if entry.is_dir() and not entry.name.startswith("_")
    )


def _seeds(root, config):
    run_dir = root / config
    seeds = []
    for entry in run_dir.iterdir():
        if not entry.is_dir() or entry.name.startswith("_") or not entry.name.startswith("seed"):
            continue
        suffix = entry.name[len("seed"):]
        if suffix.isdigit():
            seeds.append(int(suffix))
    return sorted(seeds)


def _run_dir(root, config, seed):
    if config == "shipped":
        return root / config
    return root / config / f"seed{seed}"


def _cell(run_dir, config, seed, test, horizon):
    data = _read_json(run_dir / f"forecast-{test}" / "forecast.json")
    horizons = data.get("horizons") if data else None
    block = horizons.get(str(horizon)) if isinstance(horizons, dict) else None
    if not isinstance(block, dict):
        block = {}
    lidar_rmse = block.get("lidar_rmse")
    persistence_rmse = block.get("persistence_lidar_rmse")
    return {
        "config": config,
        "seed": seed,
        "test": test,
        "horizon": horizon,
        "lidar_rmse": lidar_rmse,
        "persistence_lidar_rmse": persistence_rmse,
        "skill": skill(lidar_rmse, persistence_rmse),
        "goal_offset_rmse": block.get("goal_offset_rmse"),
        "velocity_rmse": block.get("velocity_rmse"),
        "attitude_rmse": block.get("attitude_rmse"),
        "state_normalized_rmse": block.get("state_normalized_rmse"),
    }


def _collision_row(run_dir, config, seed, test):
    data = _read_json(run_dir / f"forecast-{test}" / "forecast.json")
    block = data.get("one_step_collision_all_transitions") if data else None
    if not isinstance(block, dict):
        block = {}
    return {
        "config": config,
        "seed": seed,
        "test": test,
        "recall": block.get("recall_at_0.5"),
        "precision": block.get("precision_at_0.5"),
        "brier": block.get("brier_score"),
        "base_rate_brier": block.get("base_rate_brier_score"),
    }


def _training_row(run_dir, config, seed):
    data = _read_json(run_dir / "training.json")
    if data is None:
        return None
    history = data.get("history")
    if not isinstance(history, list):
        history = []
    best_val_loss = None
    best_epoch = None
    for row in history:
        if not isinstance(row, dict):
            continue
        val_loss = row.get("val_loss")
        if val_loss is None:
            continue
        if best_val_loss is None or val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = row.get("epoch")
    return {
        "config": config,
        "seed": seed,
        "epochs": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "seconds": data.get("seconds"),
        "train_transitions": data.get("train_transitions"),
    }


def collect(root):
    """Read the run tree; returns {"cells": [...], "collision": [...], "training": [...]}."""
    root = Path(root)
    cells, collision, training = [], [], []
    for config in _configs(root):
        seeds = [0] if config == "shipped" else _seeds(root, config)
        for seed in seeds:
            run_dir = _run_dir(root, config, seed)
            for test in TESTS:
                for horizon in HORIZONS:
                    cells.append(_cell(run_dir, config, seed, test, horizon))
                collision.append(_collision_row(run_dir, config, seed, test))
            if config != "shipped":
                row = _training_row(run_dir, config, seed)
                if row is not None:
                    training.append(row)
    return {"cells": cells, "collision": collision, "training": training}


def summarise(cells):
    """Per (config, test, horizon) seed statistics over non-None skills."""
    groups = {}
    for cell in cells:
        value = cell["skill"]
        if value is None:
            continue
        groups.setdefault((cell["config"], cell["test"], cell["horizon"]), []).append(value)
    rows = []
    for config in sorted({key[0] for key in groups}):
        for test in TESTS:
            for horizon in HORIZONS:
                values = groups.get((config, test, horizon))
                if not values:
                    continue
                rows.append({
                    "config": config,
                    "test": test,
                    "horizon": horizon,
                    "seeds": len(values),
                    "skill_mean": float(sum(values) / len(values)),
                    "skill_min": float(min(values)),
                    "skill_max": float(max(values)),
                })
    return rows


def _skill_of(cells, config, seed, test, horizon):
    for cell in cells:
        if (cell["config"] == config and cell["seed"] == seed
                and cell["test"] == test and cell["horizon"] == horizon):
            return cell["skill"]
    return None


def _seed_mean_skill(cells, config, test, horizon=10):
    """Mean over seeds of horizon-10 skill; None if there is no non-None value."""
    values = [
        cell["skill"] for cell in cells
        if cell["config"] == config and cell["test"] == test
        and cell["horizon"] == horizon and cell["skill"] is not None
    ]
    if not values:
        return None
    return float(sum(values) / len(values))


def _q1(cells):
    present = sorted({c["config"] for c in cells if c["config"] in IN_DOMAIN})
    if not present:
        return None, {}
    detail = {}
    ok = True
    for config in present:
        for test in IN_DOMAIN[config]:
            per_horizon = {}
            for horizon in HORIZONS:
                mean = _seed_mean_skill(cells, config, test, horizon)
                per_horizon[horizon] = mean
                if mean is None or not mean > 0:
                    ok = False
            detail[f"{config}/{test}"] = {str(h): per_horizon[h] for h in HORIZONS}
    return bool(ok), detail


def _q2(cells):
    base = _skill_of(cells, "base", 0, "base", 10)
    shipped = _skill_of(cells, "shipped", 0, "base", 10)
    if base is None or shipped is None:
        return None, {"base_seed0": base, "shipped_seed0": shipped}
    abs_diff = float(abs(base - shipped))
    return bool(abs_diff <= 0.05), {
        "base_seed0": base, "shipped_seed0": shipped, "abs_diff": abs_diff,
    }


def _q3(cells):
    challenge = _seed_mean_skill(cells, "challenge", "challenge")
    base = _seed_mean_skill(cells, "base", "challenge")
    if challenge is None or base is None:
        return None, {"challenge": challenge, "base": base}
    delta = float(challenge - base)
    return bool(delta >= 0.05), {"challenge": challenge, "base": base, "delta": delta}


def _q4(cells, half_index):
    values = {}
    for test in TESTS:
        mixed = _seed_mean_skill(cells, "mixed", test)
        specialist = _seed_mean_skill(cells, SPECIALISTS[test][half_index], test)
        values[test] = {"mixed": mixed, "specialist": specialist}
        if mixed is None or specialist is None:
            return None, values
    ok = all(
        v["mixed"] >= v["specialist"] - (0.03 if half_index == 1 else 0.05)
        for v in values.values()
    )
    return bool(ok), values


def _q5(collision):
    rows = [
        row for row in collision
        if row["config"] in IN_DOMAIN and row["test"] in IN_DOMAIN[row["config"]]
    ]
    if not rows:
        return None, {}
    detail = {}
    ok = True
    for row in rows:
        recall, precision = row["recall"], row["precision"]
        brier, base_rate = row["brier"], row["base_rate_brier"]
        detail[f"{row['config']}/{row['seed']}/{row['test']}"] = {
            "recall": recall, "precision": precision, "brier": brier,
            "base_rate_brier": base_rate,
        }
        good = (
            recall is not None and precision is not None
            and brier is not None and base_rate is not None
            and recall >= 0.70 and precision >= 0.25 and brier < base_rate
        )
        if not good:
            ok = False
    return bool(ok), detail


def _q6(cells):
    configs = sorted({c["config"] for c in cells if c["config"] != "shipped"})
    detail = {}
    checked = 0
    ok = True
    for config in configs:
        for test in TESTS:
            values = [
                cell["skill"] for cell in cells
                if cell["config"] == config and cell["test"] == test
                and cell["horizon"] == 10 and cell["skill"] is not None
            ]
            if len(values) < 2:
                continue
            span = float(max(values) - min(values))
            detail[f"{config}/{test}"] = {
                "seeds": len(values), "max": float(max(values)),
                "min": float(min(values)), "span": span,
            }
            checked += 1
            if not span <= 0.04:
                ok = False
    if checked == 0:
        return None, detail
    return bool(ok), detail


def predictions(cells, collision):
    """Verdicts Q1..Q6, each {"pass": bool or None, "detail": {...}}."""
    q1, q2, q3 = _q1(cells), _q2(cells), _q3(cells)
    q4a, q4b = _q4(cells, 1), _q4(cells, 0)
    q5, q6 = _q5(collision), _q6(cells)
    return {
        "Q1": {"pass": q1[0], "detail": q1[1]},
        "Q2": {"pass": q2[0], "detail": q2[1]},
        "Q3": {"pass": q3[0], "detail": q3[1]},
        "Q4a": {"pass": q4a[0], "detail": q4a[1]},
        "Q4b": {"pass": q4b[0], "detail": q4b[1]},
        "Q5": {"pass": q5[0], "detail": q5[1]},
        "Q6": {"pass": q6[0], "detail": q6[1]},
    }


def _histories(root):
    """Per-epoch val_loss histories: {config: {seed: [val_loss, ...]}}."""
    root = Path(root)
    out = {}
    for config in _configs(root):
        if config == "shipped":
            continue
        per_seed = {}
        for seed in _seeds(root, config):
            data = _read_json(root / config / f"seed{seed}" / "training.json")
            if data is None:
                continue
            history = data.get("history")
            if not isinstance(history, list):
                continue
            losses = [
                row["val_loss"] for row in history
                if isinstance(row, dict) and row.get("val_loss") is not None
            ]
            if losses:
                per_seed[seed] = [float(v) for v in losses]
        if per_seed:
            out[config] = per_seed
    return out


def _plot_val_loss(histories, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = sorted(histories)
    columns = max(len(configs), 1)
    figure, axes = plt.subplots(1, columns, squeeze=False, figsize=(3.2 * columns, 3.6))
    for ax, config in zip(axes[0], configs):
        per_seed = histories[config]
        arrays = [np.asarray(per_seed[seed], dtype=float) for seed in sorted(per_seed)]
        for array in arrays:
            ax.plot(np.arange(len(array)), array, color="0.6", linewidth=0.8)
        if arrays:
            length = max(len(array) for array in arrays)
            lows = np.array([
                min(float(array[i]) for array in arrays if len(array) > i)
                for i in range(length)
            ])
            highs = np.array([
                max(float(array[i]) for array in arrays if len(array) > i)
                for i in range(length)
            ])
            ax.fill_between(np.arange(length), lows, highs, color="0.3", alpha=0.3)
        ax.set_title(config)
        ax.set_xlabel("epoch")
        ax.set_ylabel("val_loss")
    figure.suptitle("Per-config val_loss histories (one panel per config; panels are not comparable)")
    figure.tight_layout()
    figure.savefig(output / "val_loss.png")
    plt.close(figure)


def _plot_skill(cells, test, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = sorted({c["config"] for c in cells if c["test"] == test})
    figure, ax = plt.subplots()
    for config in configs:
        xs, means, lows, highs = [], [], [], []
        for horizon in HORIZONS:
            values = [
                cell["skill"] for cell in cells
                if cell["config"] == config and cell["test"] == test
                and cell["horizon"] == horizon and cell["skill"] is not None
            ]
            if not values:
                continue
            xs.append(horizon)
            means.append(float(np.mean(values)))
            lows.append(float(min(values)))
            highs.append(float(max(values)))
        if not xs:
            continue
        style = {"linestyle": "--"} if config == "shipped" else {}
        ax.plot(xs, means, label=config, **style)
        ax.fill_between(xs, lows, highs, alpha=0.2)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.text(HORIZONS[0], 0.0, " persistence", va="bottom", ha="left", fontsize=8)
    ax.set_title(f"Skill vs horizon ({test})")
    ax.set_xlabel("horizon")
    ax.set_ylabel("skill")
    ax.legend()
    figure.tight_layout()
    figure.savefig(output / f"skill_{test}.png")
    plt.close(figure)


def main(root, output):
    root = Path(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = collect(root)
    matrix = {
        "cells": data["cells"],
        "collision": data["collision"],
        "training": data["training"],
        "summary": summarise(data["cells"]),
        "predictions": predictions(data["cells"], data["collision"]),
    }
    with open(output / "matrix.json", "w") as fh:
        json.dump(matrix, fh, indent=2)
    _plot_val_loss(_histories(root), output)
    for test in TESTS:
        _plot_skill(data["cells"], test, output)
    return matrix


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
