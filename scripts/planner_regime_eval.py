"""Offline evaluation of the planner's regime: per-stratum step metrics, rollout MSE, pooled
collision metrics and (optionally) a Platt report on the imagined (planner-fed) logits."""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dreamnav import planner_regime
from dreamnav.calibrate import _read_validation_data, fit_platt, one_step_logits
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.model import checkpoint_calibration, load_world_model, prediction_difference

STRATA = ("all", "h_le_22", "h_gt_22")      # h <= 22 / h > 22


def in_stratum(record, stratum):
    if stratum == "all":
        return True
    if stratum == "h_le_22":
        return record["h"] <= 22
    return record["h"] > 22


def _step_values(record, row, std):
    """Per-step values for row k-1 of one record, exactly as in step_metrics:
    (state, state_no_goal, lidar or None, nll_term, brier_term, label, implausible)."""
    error = prediction_difference(torch.as_tensor(record["predictions"][row], dtype=torch.float32),
                                  torch.as_tensor(record["targets"][row], dtype=torch.float32))
    error = np.asarray(error).astype(np.float64)
    scaled = error / std
    valid = record["validity"][row]
    risk = float(record["risks"][row])
    clipped = min(max(risk, 1e-7), 1. - 1e-7)
    y = int(record["labels"][row])
    return (float(np.mean(scaled[32:44] ** 2)),
            float(np.mean(scaled[32:41] ** 2)),
            float(np.mean(error[:32][valid] ** 2)) if bool(valid.any()) else None,
            -float(y * math.log(clipped) + (1 - y) * math.log(1. - clipped)),
            float((risk - y) ** 2),
            y,
            bool(not record["plausible"][row]))


def step_metrics(records, std, k):
    """Metrics over the records that have step k (1-based, i.e. record["steps"] >= k), using row k-1:
    error = prediction_difference(torch pred, torch target) (float64 numpy after)
    n                  number of such records
    state_mse          mean over records of mean over channels 32:44 of (error / std)^2
    state_mse_no_goal  same over channels 32:41
    lidar_mse          mean over records with any valid ray of mean over valid rays of error[:32]^2; None if none
    positives          int(sum of labels)
    collision_nll      mean of -(y log p + (1-y) log(1-p)), p = clip(risk, 1e-7, 1 - 1e-7)
    collision_brier    mean of (risk - y)^2
    implausible_rate   mean of (not plausible)
    Returns None if n == 0."""
    selected = [record for record in records if record["steps"] >= k]
    n = len(selected)
    if n == 0:
        return None
    states, no_goals, lidars, nlls, briers = [], [], [], [], []
    positives, implausible = 0, 0
    for record in selected:
        state, no_goal, lidar, nll_term, brier_term, y, bad = _step_values(record, k - 1, std)
        states.append(state)
        no_goals.append(no_goal)
        if lidar is not None:
            lidars.append(lidar)
        nlls.append(nll_term)
        briers.append(brier_term)
        positives += y
        implausible += int(bad)
    return {"n": n,
            "state_mse": float(np.mean(states)),
            "state_mse_no_goal": float(np.mean(no_goals)),
            "lidar_mse": float(np.mean(lidars)) if lidars else None,
            "positives": int(positives),
            "collision_nll": float(np.mean(nlls)),
            "collision_brier": float(np.mean(briers)),
            "implausible_rate": implausible / n}


def _rollout_metric(records, stratum, key, std):
    values = []
    for record in records:
        if not record["regular"] or not in_stratum(record, stratum):
            continue
        per_step = []
        for row in range(record["steps"]):
            values_row = _step_values(record, row, std)
            value = values_row[0] if key == "state" else values_row[1] if key == "state_no_goal" else values_row[2]
            if value is not None:
                per_step.append(value)
        if per_step:
            values.append(float(np.mean(per_step)))
    return float(np.mean(values)) if values else None


def _pooled(records, stratum, std):
    n_steps, positives, implausible = 0, 0, 0
    nlls, briers = [], []
    for record in records:
        if not in_stratum(record, stratum):
            continue
        for row in range(record["steps"]):
            _, _, _, nll_term, brier_term, y, bad = _step_values(record, row, std)
            n_steps += 1
            positives += y
            implausible += int(bad)
            nlls.append(nll_term)
            briers.append(brier_term)
    if n_steps == 0:
        return {"n_steps": 0, "positives": 0, "collision_nll": None, "collision_brier": None,
                "implausible_rate": None}
    return {"n_steps": n_steps, "positives": positives, "collision_nll": float(np.mean(nlls)),
            "collision_brier": float(np.mean(briers)), "implausible_rate": implausible / n_steps}


def summarize(records, std):
    """{"strata": {stratum: {"regular": {str(k): step_metrics(...)}, "all": {...}}  for k in 1..10, None entries kept},
        "rollout_mse": {stratum: {"state", "state_no_goal", "lidar"}}      # S6, the PRIMARY offline metric
            each = mean over REGULAR records in the stratum of (mean over that record's steps of the per-step
            value, per-step values defined exactly as in step_metrics); for "lidar", steps with no valid ray
            are skipped and a record with none is excluded; a value is None if no record contributes.
        "pooled": {stratum: {"n_steps", "positives", "collision_nll", "collision_brier", "implausible_rate"}}
            over ALL records (regular and collision-end) and all their steps, each step weighted once
            (n-weighted over k); same per-step formulas as step_metrics; None if no step.
        "anchors_regular": count of regular records, "anchors_collision_end": count of collision_end records,
        "anchors": len(records), "h_share_gt_22": share of regular records with h > 22 (None if none)}"""
    std = np.asarray(std, dtype=np.float64)
    strata = {}
    for stratum in STRATA:
        regular = [r for r in records if r["regular"] and in_stratum(r, stratum)]
        everything = [r for r in records if in_stratum(r, stratum)]
        strata[stratum] = {"regular": {str(k): step_metrics(regular, std, k) for k in range(1, 11)},
                           "all": {str(k): step_metrics(everything, std, k) for k in range(1, 11)}}
    regular = [r for r in records if r["regular"]]
    return {
        "strata": strata,
        "rollout_mse": {stratum: {"state": _rollout_metric(records, stratum, "state", std),
                                  "state_no_goal": _rollout_metric(records, stratum, "state_no_goal", std),
                                  "lidar": _rollout_metric(records, stratum, "lidar", std)}
                        for stratum in STRATA},
        "pooled": {stratum: _pooled(records, stratum, std) for stratum in STRATA},
        "anchors_regular": len(regular),
        "anchors_collision_end": sum(1 for r in records if r["collision_end"]),
        "anchors": len(records),
        "h_share_gt_22": (sum(1 for r in regular if r["h"] > 22) / len(regular)) if regular else None,
    }


def threshold(a, b):
    """sigmoid(a * log(r / (1 - r)) + b), r = MPCConfig().risk_threshold: dreamnav.calibrate.calibrate's formula."""
    r = MPCConfig().risk_threshold
    return float(torch.sigmoid(torch.tensor(a * math.log(r / (1. - r)) + b, dtype=torch.float64)).item())


def nll(logits, labels, a, b):
    """float(BCE-with-logits(a * z + b, y)), z, y float64."""
    z = torch.as_tensor(np.asarray(logits, dtype=np.float64))
    y = torch.as_tensor(np.asarray(labels, dtype=np.float64))
    return float(F.binary_cross_entropy_with_logits(a * z + b, y))


def platt_report(logits, labels, teacher_logits, teacher_labels, own_a, own_b):
    """{"planner": {"a", "b", "threshold"}, "teacher_refit": {"a", "b", "threshold"},
        "own": {"a": own_a, "b": own_b},
        "imagined_nll": {"planner": nll(logits, labels, planner a, b),
                         "teacher_refit": nll(logits, labels, teacher a, b), "own": nll(logits, labels, own_a, own_b)},
        "teacher_nll_on_teacher_steps": nll(teacher_logits, teacher_labels, teacher a, b),
        "positives": int(labels.sum()), "n": len(labels)}
    planner (a, b) = fit_platt(logits, labels); teacher_refit (a, b) = fit_platt(teacher_logits, teacher_labels).
    NaN-logit rule (T2 review NIT 2): before any fit or nll, steps whose planner logit is non-finite are
    masked out of BOTH logits and labels (joint mask); the count is reported as "nan_masked" (int), and
    "n", "positives" and every nll are over the kept steps. The
    teacher pair gets the same mask with its own "teacher_nan_masked". A test feeds one NaN logit and
    asserts the fit equals the fit on the remaining steps and nan_masked == 1."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    t_z = np.asarray(teacher_logits, dtype=np.float64)
    t_y = np.asarray(teacher_labels, dtype=bool)
    keep = np.isfinite(z)
    nan_masked = int((~keep).sum())
    kept_z, kept_y = z[keep], y[keep]
    teacher_keep = np.isfinite(t_z)
    teacher_nan_masked = int((~teacher_keep).sum())
    kept_t_z, kept_t_y = t_z[teacher_keep], t_y[teacher_keep]
    a, b = fit_platt(torch.as_tensor(kept_z, dtype=torch.float32), kept_y)
    t_a, t_b = fit_platt(torch.as_tensor(kept_t_z, dtype=torch.float32), kept_t_y)
    return {
        "planner": {"a": float(a), "b": float(b), "threshold": threshold(a, b)},
        "teacher_refit": {"a": float(t_a), "b": float(t_b), "threshold": threshold(t_a, t_b)},
        "own": {"a": float(own_a), "b": float(own_b)},
        "imagined_nll": {"planner": nll(kept_z, kept_y, a, b),
                         "teacher_refit": nll(kept_z, kept_y, t_a, t_b),
                         "own": nll(kept_z, kept_y, own_a, own_b)},
        "teacher_nll_on_teacher_steps": nll(kept_t_z, kept_t_y, t_a, t_b),
        "positives": int(kept_y.sum()),
        "n": int(len(kept_y)),
        "nan_masked": nan_masked,
        "teacher_nan_masked": teacher_nan_masked,
    }


def _git_code():
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                              capture_output=True, text=True, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git_dirty():
    try:
        proc = subprocess.run(["git", "status", "--porcelain"], cwd=Path(__file__).resolve().parents[1],
                              capture_output=True, text=True, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(proc.stdout.strip()) if proc.returncode == 0 else None


def main(argv=None):
    """--world PATH --data DIR [DIR ...] --mode {waypoint,subgoal} [--keep K] [--truncate N]
       [--fit-platt] --output OUT.json
    Refuses an existing --output (exit code 2, message containing "exists").
    model, checkpoint = load_world_model(world); a, b, _ = checkpoint_calibration(checkpoint)
    env_config = EnvConfig(**checkpoint["env_config"]); _, episodes = _read_validation_data(checkpoint, data)
    records = [r for ep in episodes for r in planner_regime.replay(model, ep, mode, a, b, env_config, keep, truncate)]
    out = {"world", "data", "mode", "keep", "truncate", "episodes": len(episodes),
           "distinct_collisions": number of segments whose last step is a collision,
           "code": git HEAD SHA (subprocess `git rev-parse HEAD`), "dirty": git status --porcelain non-empty,
           "std_sha": sha256 of model.std as float32 bytes} | summarize(records, model.std numpy)
    with --fit-platt: raw = [r for ep in episodes for r in replay(model, ep, mode, 1., 0., env_config, keep, truncate)];
       out["platt"] = platt_report(np.concatenate(raw logits), np.concatenate(raw labels),
                                   *one_step_logits(model, episodes), a, b)
       (a ValueError from the fit is recorded as out["platt"] = {"error": message}; the metrics are kept)
    Writes JSON (indent 1), prints one line with episodes, anchors and rollout_mse["all"]["state"]."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", required=True)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--mode", required=True, choices=("waypoint", "subgoal"))
    parser.add_argument("--keep", type=int, default=None)
    parser.add_argument("--truncate", type=int, default=None)
    parser.add_argument("--fit-platt", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        parser.error(f"{output} already exists; choose another output path.")
    model, checkpoint = load_world_model(args.world)
    a, b, _ = checkpoint_calibration(checkpoint)
    env_config = EnvConfig(**checkpoint["env_config"])
    _, episodes = _read_validation_data(checkpoint, args.data)
    records = [r for ep in episodes
               for r in planner_regime.replay(model, ep, args.mode, a, b, env_config, args.keep, args.truncate)]
    distinct_collisions = sum(int(ep["collisions"][end - 1]) for ep in episodes
                              for _, end, _ in planner_regime.segment_legs(ep))
    out = {"world": str(args.world), "data": [str(data) for data in args.data], "mode": args.mode,
           "keep": args.keep, "truncate": args.truncate, "episodes": len(episodes),
           "distinct_collisions": distinct_collisions, "code": _git_code(), "dirty": _git_dirty(),
           "std_sha": hashlib.sha256(np.asarray(model.std, dtype=np.float32).tobytes()).hexdigest()}
    out |= summarize(records, np.asarray(model.std))
    if args.fit_platt:
        raw = [r for ep in episodes
               for r in planner_regime.replay(model, ep, args.mode, 1., 0., env_config, args.keep, args.truncate)]
        try:
            out["platt"] = platt_report(np.concatenate([r["logits"] for r in raw]),
                                        np.concatenate([r["labels"] for r in raw]),
                                        *one_step_logits(model, episodes), a, b)
        except ValueError as error:                   # keep the replay's metrics when a fit refuses
            out["platt"] = {"error": str(error)}
    with open(output, "w") as handle:
        json.dump(out, handle, indent=1)
        handle.write("\n")
    print(f"episodes={out['episodes']} anchors={out['anchors']} "
          f"rollout_mse.all.state={out['rollout_mse']['all']['state']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
