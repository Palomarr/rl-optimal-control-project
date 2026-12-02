"""Platt calibration of the world model's one-step collision logits (W1)."""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import EnvConfig, MPCConfig, save_json
from .data import read_episodes, segments
from .evaluate import validate_config
from .model import load_world_model
from .planner_regime import imagined_logits, layout_matches
from .train import check_training_input


def one_step_logits(model, episodes):
    """Teacher-forced one-step collision logits of every transition.

    Returns (float32 tensor [N] in episode order then step order, bool array [N]).
    """
    logits = []
    labels = []
    with torch.inference_mode():
        for episode in episodes:
            for begin, end in segments(episode):
                hidden = None
                for start in range(begin, end, 128):
                    stop = min(start + 128, end)
                    _, logit, hidden = model(torch.tensor(episode["observations"][None, start:stop], dtype=torch.float32),
                                             torch.tensor(episode["actions"][None, start:stop], dtype=torch.float32), hidden)
                    logits.append(logit.flatten())
                    labels.extend(episode["collisions"][start:stop].tolist())
    return torch.cat(logits).to(dtype=torch.float32), np.asarray(labels, dtype=bool)


def fit_platt(logits, labels, weight=None):
    """Fit (a, b) so that sigmoid(a * z + b) matches the labels; returns Python floats.
    weight None: unweighted, exactly as before. Otherwise a positive finite weight per row, normalised to mean 1."""
    labels = np.asarray(labels)
    if labels.all() or not labels.any():
        raise ValueError("Platt calibration needs labels holding both classes (a collision and a non-collision).")
    if weight is not None:
        weight = np.asarray(weight, dtype=np.float64)
        if weight.shape != labels.shape or not np.all(np.isfinite(weight)) or not np.all(weight > 0):
            raise ValueError("Platt weight must be one finite, positive weight per label.")
        w = torch.as_tensor(weight / weight.mean(), dtype=torch.float64)
    z = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.float64)
    params = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([params], lr=1.0, max_iter=500, tolerance_grad=1e-12,
                                  tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        if weight is None:
            loss = F.binary_cross_entropy_with_logits(params[0] * z + params[1], y)
        else:
            loss = F.binary_cross_entropy_with_logits(params[0] * z + params[1], y, weight=w)
        loss.backward()
        return loss

    optimizer.step(closure)
    return params[0].item(), params[1].item()


def _read_validation_data(checkpoint, data):
    """Read DIR/val for every data directory, in order, checking rule 4 for each.

    Returns ([Path(directory), ...], episodes). Error messages name the directory as passed.
    """
    directories = [Path(data)] if isinstance(data, (str, os.PathLike)) else [Path(d) for d in data]
    if not directories:
        raise ValueError("Give at least one data directory.")
    episodes = []
    for directory in directories:
        validation = directory / "val"
        manifest = json.loads((validation / "manifest.json").read_text())
        validate_config(checkpoint["env_config"], EnvConfig(**manifest["env_config"]))
        if any(entry[0] == "risky" for entry in manifest.get("mix", {}).get("pilots", [])):
            raise ValueError(f"{directory} was collected with the risky pilot and cannot be used for calibration.")
        directory_episodes = read_episodes(validation)
        check_training_input(validation, manifest, directory_episodes)
        if {int(episode["layout_id"]) for episode in directory_episodes} & set(checkpoint["train_layout_ids"]):
            raise ValueError(f"{directory} overlaps the training layouts of its checkpoint.")
        episodes.extend(directory_episodes)
    return directories, episodes


def calibrate(world, data, output, uncalibrated_threshold=None, regime="teacher", dedupe=False):
    """Fit a Platt calibration on validation data and save a calibrated checkpoint.

    regime "teacher" (default): teacher-forced one-step logits, exactly as before.
    regime "planner": the logits the planner sees on imagined steps (planner_regime.imagined_logits,
    subgoal mode) on challenge validation episodes whose goals match their layouts.
    dedupe (planner regime only): weight each real transition once (1 / number of surviving rows sharing its episode and transition).
    """
    if regime not in ("teacher", "planner"):
        raise ValueError(f"Unknown calibration regime {regime!r}; choose 'teacher' or 'planner'.")
    if dedupe and regime != "planner":
        raise ValueError("dedupe needs regime 'planner'; the teacher regime has one row per transition.")
    output = Path(output)
    if output.exists():
        raise ValueError(f"{output} already exists; choose another output path.")
    model, checkpoint = load_world_model(world)
    if "collision_a" in checkpoint:
        raise ValueError(f"{world} is already calibrated; calibrate its uncalibrated source instead.")
    directories, episodes = _read_validation_data(checkpoint, data)
    weight = None
    nan_masked = 0
    if regime == "planner":
        for episode in episodes:
            if not layout_matches(episode):
                raise ValueError(f"Episode of layout {int(episode['layout_id'])} does not match its challenge "
                                 f"layout; planner-regime calibration needs challenge episodes with goals and positions.")
        if dedupe:
            logits, labels, keys = imagined_logits(model, episodes, "subgoal", EnvConfig(**checkpoint["env_config"]), keys=True)
        else:
            logits, labels = imagined_logits(model, episodes, "subgoal", EnvConfig(**checkpoint["env_config"]))
        finite = torch.isfinite(logits)
        nan_masked = int((~finite).sum())
        keep = finite.numpy()
        logits = logits[finite]
        labels = np.asarray(labels)[keep]
        if dedupe:
            keys = keys[keep]
            _, inverse, counts = np.unique(keys[:, :2], axis=0, return_inverse=True, return_counts=True)
            weight = 1.0 / counts[inverse.reshape(-1)]
        if logits.numel() == 0 or float(logits.std()) < 1e-6:
            raise ValueError(f"The imagined collision logits are constant; refusing to write {output}.")
    else:
        logits, labels = one_step_logits(model, episodes)
    a, b = fit_platt(logits, labels) if weight is None else fit_platt(logits, labels, weight=weight)
    if a <= 0:
        raise ValueError(f"The fitted calibration slope a={a:.6f} is not positive; refusing to write {output}.")
    threshold_input = MPCConfig().risk_threshold if uncalibrated_threshold is None else uncalibrated_threshold
    threshold = torch.sigmoid(torch.tensor(a * math.log(threshold_input / (1 - threshold_input)) + b, dtype=torch.float64)).item()
    z = logits.double()
    y = torch.as_tensor(labels, dtype=torch.float64)
    calibration = {
        "data": [str(directory) for directory in directories],
        "transitions": int(z.numel()),
        "positives": int(y.sum()),
        "nll_before": float(F.binary_cross_entropy_with_logits(z, y)),
        "nll_after": float(F.binary_cross_entropy_with_logits(a * z + b, y)),
        "uncalibrated_threshold": float(threshold_input),
    }
    if regime == "planner":
        calibration["regime"] = "planner"
        calibration["nan_masked"] = nan_masked
        if dedupe:
            calibration["dedupe"] = True
            calibration["weighted_positives"] = float(weight[np.asarray(labels, dtype=bool)].sum())
            calibration["weighted_transitions"] = float(weight.sum())
    checkpoint = dict(checkpoint)
    checkpoint["collision_a"] = float(a)
    checkpoint["collision_b"] = float(b)
    checkpoint["risk_threshold"] = float(threshold)
    checkpoint["calibration"] = calibration
    torch.save(checkpoint, output)
    return {"collision_a": float(a), "collision_b": float(b), "risk_threshold": float(threshold)} | calibration


def quantile_threshold(member_logits, calibrations, member_thresholds, uncalibrated_threshold=0.85):
    """Pure rule that picks an ensemble risk threshold from the members' calibrated probabilities."""
    logits = [np.asarray(z, dtype=float) for z in member_logits]
    n = len(logits[0])
    member_count = len(logits)
    fractions = []
    probabilities = []
    for z, (slope, shift) in zip(logits, calibrations):
        probabilities.append(1.0 / (1.0 + np.exp(-(slope * z + shift))))
        fractions.append(float(np.mean((1.0 / (1.0 + np.exp(-z))) > uncalibrated_threshold)))
    target = sum(fractions) / member_count
    probability = sum(probabilities) / member_count
    if target == 0:
        threshold = sum(float(t) for t in member_thresholds) / member_count
        rule = "member_mean"
    else:
        count = max(1, math.floor(target * n + 0.5))
        ordered = np.sort(probability)[::-1]
        threshold = (ordered[count - 1] + (ordered[count] if count < n else 0.0)) / 2
        rule = "quantile"
    threshold = float(threshold)
    return {"risk_threshold": threshold, "rule": rule, "target_fraction": float(target),
            "achieved_fraction": float(np.mean(probability > threshold)),
            "transitions": int(n), "member_count": int(member_count)}


def ensemble_threshold(worlds, data, output, uncalibrated_threshold=None):
    """Pick one shared risk threshold for a set of calibrated world models."""
    output = Path(output)
    if output.exists():
        raise ValueError(f"{output} already exists; choose another output path.")
    if len(worlds) < 2:
        raise ValueError("Ensemble thresholding needs at least two world checkpoints.")
    checkpoints = []
    for world in worlds:
        model, checkpoint = load_world_model(world)
        if "collision_a" not in checkpoint:
            raise ValueError(f"{world} is not calibrated; it is missing collision_a.")
        checkpoints.append((model, checkpoint))
    member_logits = []
    calibrations = []
    member_thresholds = []
    directories = None
    for model, checkpoint in checkpoints:
        directories, episodes = _read_validation_data(checkpoint, data)
        member_logits.append(one_step_logits(model, episodes)[0])
        calibrations.append((float(checkpoint["collision_a"]), float(checkpoint["collision_b"])))
        member_thresholds.append(float(checkpoint["risk_threshold"]))
    threshold_input = MPCConfig().risk_threshold if uncalibrated_threshold is None else uncalibrated_threshold
    result = quantile_threshold(member_logits, calibrations, member_thresholds, uncalibrated_threshold=threshold_input)
    result = result | {"members": [str(world) for world in worlds],
                       "data": [str(directory) for directory in directories],
                       "uncalibrated_threshold": float(threshold_input)}
    save_json(output, result)
    return result
