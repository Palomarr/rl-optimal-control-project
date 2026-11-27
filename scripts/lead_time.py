"""Lead-time scoring and the V-L criterion: model lead heads, the range rule, and their verdict."""

import argparse
import json
from pathlib import Path

import numpy as np
import pybullet as p
import torch

from dreamnav.config import EnvConfig, save_json
from dreamnav.data import read_episodes
from dreamnav.env import lidar_directions
from dreamnav.evaluate import validate_config
from dreamnav.model import load_world_model


def reference_windows(episode, lead, far=20):
    length = len(episode["actions"])
    T = length - 1
    collisions = episode["collisions"]
    if collisions.any():
        if int(collisions.sum()) != 1 or not collisions[T]:
            return None  # a label violation: counted and skipped by the caller
    goal_changed = episode["goal_changed"]
    valid = []
    for r in range(lead - 1, length):
        s = r - lead + 1
        if s >= 0 and not goal_changed[s:r].any():
            valid.append(r)
    if collisions.any():
        crash = [T] if T in valid else []
        early = [r for r in valid if T - r > far]
        no_crash = []
    else:
        crash, early, no_crash = [], [], valid
    return {key: np.asarray(values, dtype=np.int64) for key, values in
            (("crash", crash), ("early", early), ("no_crash", no_crash))}


def model_scores(model, episode, references, lead):
    references = np.asarray(references, dtype=np.int64)
    observations = torch.as_tensor(episode["observations"])
    actions = torch.as_tensor(episode["actions"])
    goal_changed = episode["goal_changed"]
    use_lead = model.lead_steps is not None
    highest, last = [], []
    with torch.inference_mode():
        for r in references:
            r = int(r)
            s = r - lead + 1
            begin = 0
            for t in range(s):
                if goal_changed[t]:
                    begin = t + 1
            hidden = None
            for t in range(begin, s):
                _, _, hidden = model.step(observations[t:t + 1], actions[t:t + 1], hidden)
            current = observations[s:s + 1]
            probabilities = []
            for j in range(lead):
                if use_lead:
                    current, _, hidden, logit = model.step(current, actions[s + j:s + j + 1], hidden, return_lead=True)
                else:
                    current, logit, hidden = model.step(current, actions[s + j:s + j + 1], hidden)
                probabilities.append(float(torch.sigmoid(logit[0])))
            highest.append(max(probabilities))
            last.append(probabilities[-1])
    return np.asarray(highest, dtype=np.float64), np.asarray(last, dtype=np.float64)


def predicted_clearance(observation, validity, lead):
    observation = np.asarray(observation, dtype=np.float64)
    ranges = observation[:32]
    velocity = observation[32:35]
    rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(observation[35:38].tolist()))).reshape(3, 3)
    rays = lidar_directions() @ rotation.T                 # [32, 3] world-frame unit vectors
    closing = rays @ velocity                              # m/s along each ray; positive = flying toward where the ray points
    clearance = ranges - closing * lead / 10               # 10 Hz steps; signed: a ray being flown away from grows
    return float(clearance[validity].min())


def rule_scores(episode, references, lead):
    references = np.asarray(references, dtype=np.int64)
    observations = episode["observations"]
    validity = episode["sensor_validity"]
    scores = []
    for r in references:
        s = int(r) - lead + 1
        scores.append(-predicted_clearance(observations[s], validity[s], lead))
    return np.asarray(scores, dtype=np.float64)


def build_record(model, episodes, lead):
    crash_episodes, crash_scores, crash_last = [], [], []
    early_episodes, early_scores = [], []
    no_crash_episodes, no_crash_scores = [], []
    violations = 0
    for index, episode in enumerate(episodes):
        groups = reference_windows(episode, lead)
        if groups is None:
            violations += 1
            continue
        for key, (episodes_out, scores_out) in {
            "crash": (crash_episodes, crash_scores),
            "early": (early_episodes, early_scores),
            "no_crash": (no_crash_episodes, no_crash_scores),
        }.items():
            references = groups[key]
            if references.size == 0:
                continue
            if model is None:
                scores = rule_scores(episode, references, lead)
            else:
                scores, last = model_scores(model, episode, references, lead)
            episodes_out.extend([index] * references.size)
            scores_out.extend(scores.tolist())
            if key == "crash":
                crash_last.extend((scores if model is None else last).tolist())
    return {
        "crash": (np.asarray(crash_episodes, dtype=np.int64), np.asarray(crash_scores, dtype=np.float64)),
        "early": (np.asarray(early_episodes, dtype=np.int64), np.asarray(early_scores, dtype=np.float64)),
        "no_crash": (np.asarray(no_crash_episodes, dtype=np.int64), np.asarray(no_crash_scores, dtype=np.float64)),
        "crash_last": np.asarray(crash_last, dtype=np.float64),
        "label_violations": violations,
        "episodes": len(episodes),
    }


def auc(positives, negatives, positive_weights=None, negative_weights=None):
    positives = np.asarray(positives, dtype=np.float64)
    negatives = np.asarray(negatives, dtype=np.float64)
    if positives.size == 0 or negatives.size == 0:
        return None
    positive_weights = np.ones(positives.size) if positive_weights is None else np.asarray(positive_weights, dtype=np.float64)
    negative_weights = np.ones(negatives.size) if negative_weights is None else np.asarray(negative_weights, dtype=np.float64)
    weights = positive_weights[:, None] * negative_weights[None, :]
    total = weights.sum()
    if total == 0:
        return None
    pairs = ((positives[:, None] > negatives[None, :]).astype(np.float64)
             + 0.5 * (positives[:, None] == negatives[None, :]).astype(np.float64))
    return float((pairs * weights).sum() / total)


def alarm_threshold(controls):
    v = np.sort(np.asarray(controls, dtype=np.float64))
    n = len(v)
    return float(v[(95 * n + 99) // 100 - 1])


def metrics(record):
    crash, early, no_crash = record["crash"], record["early"], record["no_crash"]
    crash_scores = crash[1]
    pooled = np.concatenate([early[1], no_crash[1]]) if early[1].size + no_crash[1].size else np.array([], dtype=np.float64)
    threshold = alarm_threshold(pooled) if pooled.size else None

    def rate(scores):
        if scores.size == 0 or threshold is None:
            return None
        return float((scores > threshold).mean())

    crash_last = record["crash_last"]
    return {
        "n_crash": int(crash_scores.size),
        "n_early": int(early[1].size),
        "n_no_crash": int(no_crash[1].size),
        "episodes_crash": int(np.unique(crash[0]).size),
        "episodes_early": int(np.unique(early[0]).size),
        "episodes_no_crash": int(np.unique(no_crash[0]).size),
        "auc_early": auc(crash_scores, early[1]),
        "auc_no_crash": auc(crash_scores, no_crash[1]),
        "threshold": threshold,
        "recall": rate(crash_scores),
        "false_alarm_early": rate(early[1]),
        "false_alarm_no_crash": rate(no_crash[1]),
        "crash_last": {"n": int(crash_last.size),
                       "p50": float(np.percentile(crash_last, 50)) if crash_last.size else None,
                       "p90": float(np.percentile(crash_last, 90)) if crash_last.size else None},
    }


def sparse_alarms(record, threshold):
    episodes, scores = record["no_crash"]
    if scores.size == 0:
        return {"windows": 0, "window_alarm_rate": None, "episodes": 0, "episode_alarm_rate": None}
    alarms = scores > threshold
    episode_count = int(np.unique(episodes).size)
    return {
        "windows": int(scores.size),
        "window_alarm_rate": float(alarms.mean()),
        "episodes": episode_count,
        "episode_alarm_rate": float(np.unique(episodes[alarms]).size / episode_count),
    }


def bootstrap_difference(arm, other, episodes, resamples=2000, seed=0):
    rng = np.random.default_rng(seed)
    kept = []
    for _ in range(resamples):
        counts = np.bincount(rng.integers(0, episodes, episodes), minlength=episodes)
        sides = []
        for records in (arm, other):
            values = []
            for record in records:
                value = auc(np.repeat(record["crash"][1], counts[record["crash"][0]]),
                            np.repeat(record["early"][1], counts[record["early"][0]]))
                if value is None:
                    values = None
                    break
                values.append(value)
            if values is None:
                break
            sides.append(float(np.mean(values)))
        if len(sides) == 2:
            kept.append(sides[0] - sides[1])

    def unweighted(records):
        values = [auc(r["crash"][1], r["early"][1]) for r in records]
        if any(v is None for v in values):
            return None
        return float(np.mean(values))

    left, right = unweighted(arm), unweighted(other)
    difference = None if left is None or right is None else left - right
    if not kept:
        return {"difference": difference, "low": None, "high": None,
                "resamples": resamples, "used": 0, "excludes_zero": False}
    low, high = float(np.percentile(kept, 2.5)), float(np.percentile(kept, 97.5))
    return {"difference": difference, "low": low, "high": high,
            "resamples": resamples, "used": len(kept), "excludes_zero": bool(low > 0 or high < 0)}


def verdict(arm_metrics, comparison, rule, arm_sparse_rates, baseline_sparse_rate, arm_auc1, comparison_auc1):
    mean_auc_early = float(np.mean([m["auc_early"] for m in arm_metrics]))
    mean_recall = float(np.mean([m["recall"] for m in arm_metrics]))
    mean_sparse_rate = float(np.mean(arm_sparse_rates))
    pass_1 = mean_auc_early >= 0.75 and mean_recall >= 0.40
    pass_2 = comparison["low"] is not None and comparison["low"] > 0
    pass_3 = rule["low"] is not None and rule["low"] > 0
    pass_4 = (baseline_sparse_rate is not None
              and mean_sparse_rate <= baseline_sparse_rate + 0.01
              and max(arm_sparse_rates) <= 0.05)
    guard = (arm_auc1 is not None and comparison_auc1 is not None
             and arm_auc1 >= comparison_auc1 - 0.03)
    return {"mean_auc_early": mean_auc_early, "mean_recall": mean_recall, "mean_sparse_rate": mean_sparse_rate,
            "pass_1": bool(pass_1), "pass_2": bool(pass_2), "pass_3": bool(pass_3), "pass_4": bool(pass_4),
            "guard_auc1": bool(guard), "passed": bool(all([pass_1, pass_2, pass_3, pass_4, guard]))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", nargs="+", required=True)
    parser.add_argument("--compare", nargs="+")
    parser.add_argument("--challenge", required=True)
    parser.add_argument("--sparse", required=True)
    parser.add_argument("--transfer")
    parser.add_argument("--split", default="val")
    parser.add_argument("--leads", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--gated-lead", type=int, required=True)
    parser.add_argument("--baseline-json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if Path(args.output).exists():
        raise ValueError(f"output {args.output} already exists")
    leads = list(args.leads)
    if args.gated_lead not in leads:
        leads.append(args.gated_lead)
    if args.compare and args.baseline_json and 1 not in leads:
        raise ValueError("the AUC_1 guard needs lead 1 among --leads")
    torch.set_num_threads(1)
    sets = {"challenge": Path(args.challenge) / args.split, "sparse": Path(args.sparse) / args.split}
    if args.transfer:
        sets["transfer"] = Path(args.transfer) / args.split
    episodes = {name: read_episodes(directory) for name, directory in sets.items()}
    arm_paths = list(args.worlds)
    compare_paths = list(args.compare or [])
    loaded = {}
    for path in arm_paths + compare_paths:
        model, checkpoint = load_world_model(path)
        loaded[path] = (model, checkpoint)
    for directory in sets.values():
        manifest = json.loads((directory / "manifest.json").read_text())
        config = EnvConfig(**manifest["env_config"])
        for _, checkpoint in loaded.values():
            validate_config(checkpoint["env_config"], config)
    baseline = None
    if args.baseline_json:
        baseline = json.loads(Path(args.baseline_json).read_text())
        if len(baseline["models"]) != 1:
            raise ValueError(f"--baseline-json must hold exactly one model, found {len(baseline['models'])}")
    gated = args.gated_lead
    records, reports = {}, {}
    for path in arm_paths + compare_paths:
        model, _ = loaded[path]
        challenge_metrics, sparse_entries, transfer_metrics = {}, {}, {}
        for lead in leads:
            record = build_record(model, episodes["challenge"], lead)
            records[(path, "challenge", lead)] = record
            challenge_metrics[str(lead)] = metrics(record)
            sparse_entries[str(lead)] = sparse_alarms(build_record(model, episodes["sparse"], lead),
                                                      challenge_metrics[str(lead)]["threshold"])
        if args.transfer:
            record = build_record(model, episodes["transfer"], gated)
            records[(path, "transfer", gated)] = record
            transfer_metrics[str(gated)] = metrics(record)
        reports[path] = {"head": "lead" if model.lead_steps is not None else "collision",
                         "challenge": challenge_metrics, "sparse": sparse_entries}
        if args.transfer:
            reports[path]["transfer"] = transfer_metrics

    def counts_for(name):
        crash = no_crash = violations = 0
        for episode in episodes[name]:
            if reference_windows(episode, 1) is None:
                violations += 1
            elif episode["collisions"].any():
                crash += 1
            else:
                no_crash += 1
        return {"episodes": len(episodes[name]), "crash_episodes": crash,
                "no_crash_episodes": no_crash, "label_violations": violations}

    rule = {"challenge": {str(lead): metrics(build_record(None, episodes["challenge"], lead)) for lead in leads}}
    rule["sparse"] = {str(lead): sparse_alarms(build_record(None, episodes["sparse"], lead),
                                               rule["challenge"][str(lead)]["threshold"]) for lead in leads}
    if args.transfer:
        rule["transfer"] = {str(gated): metrics(build_record(None, episodes["transfer"], gated))}
    rule_record = build_record(None, episodes["challenge"], gated)
    bootstrap = {"rule": bootstrap_difference(
        [records[(path, "challenge", gated)] for path in arm_paths],
        [rule_record], len(episodes["challenge"]))}
    if compare_paths:
        bootstrap["comparison"] = bootstrap_difference(
            [records[(path, "challenge", gated)] for path in arm_paths],
            [build_record(loaded[path][0], episodes["challenge"], gated) for path in compare_paths],
            len(episodes["challenge"]))
    report = {"split": args.split, "leads": leads, "gated_lead": gated,
              "counts": {name: counts_for(name) for name in sets},
              "models": reports, "rule": rule, "bootstrap": bootstrap}
    if compare_paths and args.baseline_json:
        only = next(iter(baseline["models"]))
        report["verdict"] = verdict(
            arm_metrics=[reports[path]["challenge"][str(gated)] for path in arm_paths],
            comparison=bootstrap["comparison"],
            rule=bootstrap["rule"],
            arm_sparse_rates=[reports[path]["sparse"][str(gated)]["window_alarm_rate"] for path in arm_paths],
            baseline_sparse_rate=baseline["models"][only]["sparse"][str(gated)]["window_alarm_rate"],
            arm_auc1=float(np.mean([reports[path]["challenge"]["1"]["auc_early"] for path in arm_paths])),
            comparison_auc1=float(np.mean([reports[path]["challenge"]["1"]["auc_early"] for path in compare_paths])))
    save_json(args.output, report)
    return 0


if __name__ == "__main__":
    main()
