"""Per-anchor replay of the planner's regime: rollouts from logged or substituted observations. CPU only."""
import numpy as np
import torch

from .config import EnvConfig
from .data import segments
from .layouts import challenge_layout
from .model import collision_probability
from .route_subgoals import subgoal

HORIZON = 10          # equals MPCConfig().horizon; a test pins it


def plausible(previous, prediction, risk, env_config):
    """Bool tensor [n]: the planner's validity test for one rollout step, exactly as in
    CEMPlanner._member_rollout:
        finite = torch.isfinite(prediction).all(-1) & torch.isfinite(risk)
        ok = (prediction[:, 41:44] - previous[:, 41:44]).norm(dim=-1) < .6
        ok &= prediction[:, 32:35].norm(dim=-1) < 4
        ok &= prediction[:, :32].min(-1).values > -.25
        ok &= prediction[:, :32].max(-1).values < env_config.lidar_range + .5
        return finite & ok
    previous, prediction: [n, 44]; risk: [n]."""
    finite = torch.isfinite(prediction).all(-1) & torch.isfinite(risk)
    ok = (prediction[:, 41:44] - previous[:, 41:44]).norm(dim=-1) < .6
    ok &= prediction[:, 32:35].norm(dim=-1) < 4
    ok &= prediction[:, :32].min(-1).values > -.25
    ok &= prediction[:, :32].max(-1).values < env_config.lidar_range + .5
    return finite & ok


def layout_matches(episode):
    """True iff str(episode.get("scenario", "")) == "challenge", "goals" and "positions" are in the
    episode, and challenge_layout(int(episode["layout_id"]))["goals"] has the same shape as
    episode["goals"] and np.allclose(..., atol=1e-9). Otherwise False. Never raises for a missing key."""
    if str(episode.get("scenario", "")) != "challenge":
        return False
    if "goals" not in episode or "positions" not in episode:
        return False
    try:
        expected = np.asarray(challenge_layout(int(episode["layout_id"]))["goals"])
        actual = np.asarray(episode["goals"])
    except (KeyError, TypeError, ValueError):
        return False
    return expected.shape == actual.shape and bool(np.allclose(expected, actual, atol=1e-9))


def segment_legs(episode):
    """[(begin, end, leg), ...]: data.segments(episode) in order, leg = 0, 1, 2, ... (the segment's
    ordinal, which is the env's goal_index during that segment)."""
    return [(begin, end, leg) for leg, (begin, end) in enumerate(segments(episode))]


def substituted_observations(episode, begin, end, leg):
    """Returns (observations, subgoals):
    observations: float32 copy of episode["observations"][begin:end] with columns 41:44 replaced, row by
                  row, by (s_tau - positions[tau]), the float64 difference cast to float32 on assignment;
    subgoals:     float64 [end - begin, 3], s_tau for each row.
    path = challenge_layout(int(episode["layout_id"]))["paths"][leg]
    waypoint = np.asarray(episode["goals"][leg], dtype=np.float64)
    arc = 0.0 at begin; for tau in begin..end-1:
        s_tau, arc = subgoal(path, waypoint, np.asarray(episode["positions"][tau], dtype=np.float64), arc)
    (This is RouteSubgoalController.set_context + act, with arc reset when the leg changes.)"""
    observations = np.array(episode["observations"][begin:end], dtype=np.float32, copy=True)
    subgoals = np.empty((end - begin, 3), dtype=np.float64)
    path = challenge_layout(int(episode["layout_id"]))["paths"][leg]
    waypoint = np.asarray(episode["goals"][leg], dtype=np.float64)
    arc = 0.0
    for row, tau in enumerate(range(begin, end)):
        position = np.asarray(episode["positions"][tau], dtype=np.float64)
        s_tau, arc = subgoal(path, waypoint, position, arc)
        subgoals[row] = s_tau
        observations[row, 41:44] = (s_tau - position).astype(np.float32)
    return observations, subgoals


def anchors(episode):
    """List of dicts, sorted by t, one per distinct t:
    {"begin", "end", "leg", "t", "steps", "regular", "collision_end"} (ints and bools).
    For each (begin, end, leg) in segment_legs(episode):
      regular       = {t for t in range(begin, end - HORIZON + 1, 5)}       # t + HORIZON <= end
      collision_end = {t for t in range(max(begin, end - HORIZON), end)} if bool(episode["collisions"][end - 1]) else set()
      for t in sorted(regular | collision_end): steps = min(HORIZON, end - t)"""
    records = []
    for begin, end, leg in segment_legs(episode):
        regular = {t for t in range(begin, end - HORIZON + 1, 5)}
        if bool(episode["collisions"][end - 1]):
            collision_end = {t for t in range(max(begin, end - HORIZON), end)}
        else:
            collision_end = set()
        for t in sorted(regular | collision_end):
            records.append({"begin": begin, "end": end, "leg": leg, "t": t,
                            "steps": min(HORIZON, end - t),
                            "regular": t in regular, "collision_end": t in collision_end})
    return records


def rollout(model, hidden, observation, actions, a, b, env_config, keep=None):
    """CEMPlanner._member_rollout for n = 1, without the score. Under torch.inference_mode():
      expand = HORIZON if keep is None else model.context - keep
        (keep is not None and the model has no `context` attribute -> ValueError containing "keep")
      h = model.expand_hidden(hidden, 1, expand)
      obs = torch.as_tensor(observation, dtype=torch.float32)[None]          # [1, 44]
      acts = torch.as_tensor(actions, dtype=torch.float32)                   # [K, 4], 1 <= K <= HORIZON
      for k in range(K):
          prediction, logits, h = model.step(obs, acts[k:k + 1], h)
          risk = collision_probability(logits, a, b).reshape(-1)
          ok = plausible(obs, prediction, risk, env_config)
          prediction = torch.nan_to_num(prediction); risk = torch.nan_to_num(risk, nan=1.)
          record prediction[0], logits.reshape(-1)[0], risk[0], ok[0]
          obs = prediction
    Returns {"predictions": float32 [K, 44], "logits": float32 [K], "risks": float32 [K],
             "plausible": bool [K]} as numpy arrays."""
    if keep is None:
        expand = HORIZON
    elif not hasattr(model, "context"):
        raise ValueError(f"keep={keep} requires a model with a `context` attribute")
    else:
        expand = model.context - keep
    predictions, logits_list, risks, oks = [], [], [], []
    with torch.inference_mode():
        h = model.expand_hidden(hidden, 1, expand)
        obs = torch.as_tensor(observation, dtype=torch.float32)[None]
        acts = torch.as_tensor(actions, dtype=torch.float32)
        for k in range(acts.shape[0]):
            prediction, logits, h = model.step(obs, acts[k:k + 1], h)
            risk = collision_probability(logits, a, b).reshape(-1)
            ok = plausible(obs, prediction, risk, env_config)
            prediction = torch.nan_to_num(prediction)
            risk = torch.nan_to_num(risk, nan=1.)
            predictions.append(prediction[0].numpy())
            logits_list.append(logits.reshape(-1)[0].numpy())
            risks.append(risk[0].numpy())
            oks.append(bool(ok[0]))
            obs = prediction
    return {"predictions": np.stack(predictions, axis=0).astype(np.float32),
            "logits": np.stack(logits_list, axis=0).astype(np.float32),
            "risks": np.stack(risks, axis=0).astype(np.float32),
            "plausible": np.stack(oks, axis=0).astype(bool)}


def replay(model, episode, mode, a=1.0, b=0.0, env_config=None, keep=None, truncate=None):
    """mode "waypoint" (logged inputs) or "subgoal" (substituted inputs); any other mode -> ValueError
    containing "mode". "subgoal" and not layout_matches(episode) -> ValueError containing "layout".
    env_config None -> EnvConfig(scenario="challenge").
    For each segment (begin, end, leg) and its anchors in t order:
      inputs = episode["observations"][begin:end] (float32) or substituted_observations(...)[0]
      Walk the history once per segment, under torch.inference_mode(): hidden = None at begin; before
      the anchor at t, every tau < t not yet fed is fed as
          _, _, hidden = model.step(torch.as_tensor(inputs[tau - begin])[None],
                                    torch.as_tensor(episode["actions"][tau], dtype=torch.float32)[None], hidden)
      (this is CEMPlanner.observe_transition's call; a goal change resets to None, which is the per-segment reset).
      If truncate is not None, the anchor's hidden is instead rebuilt from None by the same step call
      over taus max(begin, t - truncate) .. t - 1. The walked hidden is unaffected.
      result = rollout(model, hidden, inputs[t - begin], episode["actions"][t:t + steps], a, b, env_config, keep)
      targets = float32 copy of episode["next_observations"][t:t + steps]
      in "subgoal" mode: targets[:, 41:44] += (subgoals[t - begin] - goals[leg]).astype(float32)
    One record per anchor: the anchor dict | {"h": t - begin, "targets", "labels": collisions[t:t+steps]
    as bool, "validity": sensor_validity[t:t+steps] as bool} | result. The episode is never modified."""
    if mode not in ("waypoint", "subgoal"):
        raise ValueError(f"mode must be 'waypoint' or 'subgoal', got {mode!r}")
    if mode == "subgoal" and not layout_matches(episode):
        raise ValueError("episode does not match a challenge layout; subgoal mode needs layout_id and matching goals")
    env_config = EnvConfig(scenario="challenge") if env_config is None else env_config
    records = []
    for begin, end, leg in segment_legs(episode):
        if mode == "waypoint":
            inputs = np.array(episode["observations"][begin:end], dtype=np.float32, copy=True)
            subgoals = None
        else:
            inputs, subgoals = substituted_observations(episode, begin, end, leg)
        with torch.inference_mode():
            hidden = None
            next_fed = begin
            for anchor in anchors(episode):
                if not begin <= anchor["t"] < end:
                    continue
                t, steps = anchor["t"], anchor["steps"]
                for tau in range(next_fed, t):
                    _, _, hidden = model.step(torch.as_tensor(inputs[tau - begin])[None],
                                              torch.as_tensor(episode["actions"][tau], dtype=torch.float32)[None], hidden)
                next_fed = t
                if truncate is not None:
                    anchor_hidden = None
                    for tau in range(max(begin, t - truncate), t):
                        _, _, anchor_hidden = model.step(torch.as_tensor(inputs[tau - begin])[None],
                                                         torch.as_tensor(episode["actions"][tau], dtype=torch.float32)[None], anchor_hidden)
                else:
                    anchor_hidden = hidden
                result = rollout(model, anchor_hidden, inputs[t - begin],
                                 episode["actions"][t:t + steps], a, b, env_config, keep)
                targets = np.array(episode["next_observations"][t:t + steps], dtype=np.float32, copy=True)
                if mode == "subgoal":
                    targets[:, 41:44] += (subgoals[t - begin]
                                          - np.asarray(episode["goals"][leg], dtype=np.float64)).astype(np.float32)
                records.append({**anchor, "h": t - begin, "targets": targets,
                                "labels": np.array(episode["collisions"][t:t + steps], dtype=bool),
                                "validity": np.array(episode["sensor_validity"][t:t + steps], dtype=bool),
                                **result})
    return records


def imagined_logits(model, episodes, mode="subgoal", env_config=None, keys=False):
    """keys False: (torch float32 [N], numpy bool [N]): concatenation of record["logits"] and record["labels"]
    over replay(model, ep, mode, 1.0, 0.0, env_config) for ep in episodes, in episode, anchor and k order.
    keys True: (logits, labels, keys) with keys numpy int64 [N, 4], one row per logit, columns
    (episode index in `episodes`, absolute transition index record["t"] + k, anchor record["t"],
    1 if record["regular"] else 0), k = 0 .. len(record["logits"]) - 1, same order as the logits."""
    logits, labels, rows = [], [], []
    for index, episode in enumerate(episodes):
        for record in replay(model, episode, mode, 1.0, 0.0, env_config):
            logits.append(torch.as_tensor(record["logits"], dtype=torch.float32))
            labels.append(record["labels"])
            if keys:
                anchor = int(record["t"])
                regular = 1 if record["regular"] else 0
                rows.extend((index, anchor + k, anchor, regular) for k in range(len(record["logits"])))
    if not keys:
        return torch.cat(logits), np.concatenate(labels)
    return torch.cat(logits), np.concatenate(labels), np.asarray(rows, dtype=np.int64).reshape(-1, 4)
