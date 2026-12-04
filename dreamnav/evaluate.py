import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .config import EnvConfig, check_not_reserved, config_dict, layout_seed, save_json
from .data import STEP_KEYS, guided_action, read_episodes, save_episode, segments
from .env import DreamNavEnv
from .model import checkpoint_calibration, collision_probability, load_world_model, prediction_difference
from .planner import CEMPlanner
from .policy import load_policy, normalize
from .rule import predicted_clearance
from .veto import MARGIN, load_stop_table, veto


MPC_CONTROLLERS = {"mpc", "mpc+rule", "mpc+subgoal", "mpc+veto", "mpc+lead-veto"}
STEP_COLUMNS = ["controller", "episode", "layout_id", "step", "raw_a0", "raw_a1", "raw_a2", "raw_a3",
                "a0", "a1", "a2", "a3", "firing", "changed", "applied", "lead_alarm", "subgoal_x", "subgoal_y",
                "subgoal_z", "min_range", "x", "y", "z"]


def plotting():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/dreamnav-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def validate_config(saved, config):
    # Vary missions, not sensor, action, physics or reward definitions.
    for key, value in config_dict(config).items():
        if key not in {"scenario", "waypoints", "max_steps"} and saved[key] != value:
            raise ValueError(f"Checkpoint/environment mismatch for {key}: {saved[key]} != {value}")


class Controller:
    uses_route = False
    privileged = ()

    def __init__(self, name, config, checkpoint=None, mpc_config=None, seed=0, uncalibrated=False,
                 ensemble_config=None, disagreement_weight=0.0, rule_lead=None, rule_clearance=None,
                 stop_table=None, lead_threshold=None):
        self.name, self.config = name, config
        self.planner = self.normalizer = None
        self.mpc_planner = None
        self.training_transitions = None
        self.rule = None
        self.rule_hovers = 0
        self.stop_table = self.stop_table_path = None
        if stop_table is not None:
            self.stop_table = load_stop_table(stop_table)
            self.stop_table_path = str(stop_table)
        self.lead_threshold = lead_threshold
        self.lead_a = self.lead_b = None
        self.vetoed_steps = 0
        self.last_record = None
        if name.endswith("+subgoal") and name != "mpc+subgoal" and not self.uses_route:
            raise ValueError(f"{name} is built by dreamnav.route_subgoals.SubgoalPolicyController")
        if name in MPC_CONTROLLERS:
            if name == "mpc+subgoal" and not self.uses_route:
                raise ValueError("mpc+subgoal is built by dreamnav.route_subgoals.RouteSubgoalController")
            if name in {"mpc+veto", "mpc+lead-veto"} and self.stop_table is None:
                raise ValueError(f"{name} requires --stop-table")
            if name == "mpc+lead-veto" and lead_threshold is None:
                raise ValueError("mpc+lead-veto requires --lead-threshold")
            if checkpoint is None:
                raise ValueError("MPC requires --world checkpoint.pt")
            if isinstance(checkpoint, (list, tuple)):
                paths = [str(path) for path in checkpoint]
            else:
                paths = [str(checkpoint)]
            models, metadata, calibrations = [], [], []
            for path in paths:
                model, member_metadata = load_world_model(path)
                validate_config(member_metadata["env_config"], config)
                models.append(model)
                metadata.append(member_metadata)
                calibrations.append(checkpoint_calibration(member_metadata, uncalibrated)[:2])
            if name == "mpc+lead-veto":
                if len(paths) != 1:
                    raise ValueError("mpc+lead-veto needs exactly one --world checkpoint")
                if "lead_a" not in metadata[0] or "lead_b" not in metadata[0]:
                    raise ValueError("mpc+lead-veto needs lead_a and lead_b in the checkpoint (run calibrate --lead)")
                self.lead_a, self.lead_b = float(metadata[0]["lead_a"]), float(metadata[0]["lead_b"])
                raise NotImplementedError("T6b")
            members = len(models)
            if members == 1:
                if ensemble_config is not None:
                    raise ValueError("--ensemble-config is only for two or more --world checkpoints")
                threshold = checkpoint_calibration(metadata[0], uncalibrated)[2]
            elif uncalibrated:
                threshold = None
            else:
                if ensemble_config is None:
                    raise ValueError("two or more --world checkpoints need --ensemble-config (as written by calibrate --ensemble)")
                ensemble = json.loads(Path(ensemble_config).read_text())
                if len(ensemble["members"]) != members:
                    raise ValueError(f"--ensemble-config lists {len(ensemble['members'])} members but {members} checkpoints were given")
                threshold = ensemble["risk_threshold"]
            self.planner = CEMPlanner(models, config, mpc_config, seed, calibration=calibrations,
                                      risk_threshold=threshold, disagreement_weight=disagreement_weight)
            self.mpc_planner = {"members": paths, "calibration": [list(pair) for pair in calibrations],
                                "risk_threshold": self.planner.risk_threshold, "uncalibrated": bool(uncalibrated),
                                "disagreement_weight": float(disagreement_weight)}
            if self.planner.config.valid_quorum is not None:
                self.mpc_planner["valid_quorum"] = self.planner.config.valid_quorum
            if self.planner.config.fallback_action != "hover":
                self.mpc_planner["fallback_action"] = self.planner.config.fallback_action
            self.training_transitions = metadata[0]["train_transitions"]
            if name == "mpc+rule":
                if rule_lead is None or rule_clearance is None:
                    raise ValueError("mpc+rule requires --rule-lead and --rule-clearance")
                if int(rule_lead) < 1:
                    raise ValueError("rule_lead must be positive")
                self.rule = (int(rule_lead), float(rule_clearance))
        elif name in {"ppo", "ppo+subgoal"}:
            if checkpoint is None:
                raise ValueError("PPO requires --ppo path/to/ppo.zip")
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
            checkpoint = Path(checkpoint)
            metadata = json.loads((checkpoint.parent / "training.json").read_text())
            validate_config(metadata["env_config"], config)
            self.training_transitions = metadata["train_transitions"]
            dummy = DummyVecEnv([lambda: DreamNavEnv(config)])
            self.normalizer = VecNormalize.load(checkpoint.parent / "vecnormalize.pkl", dummy)
            self.normalizer.training = False
            self.normalizer.norm_reward = False
            self.ppo = PPO.load(checkpoint, device="cpu")
        elif name in {"policy", "policy+subgoal"}:
            if checkpoint is None:
                raise ValueError("policy requires --policy path/to/policy.pt")
            checkpoint = Path(checkpoint)
            metadata = json.loads((checkpoint.parent / "training.json").read_text())
            validate_config(metadata["env_config"], config)
            self.training_transitions = metadata["train_transitions"]
            self.policy, self.mean, self.std, self.clip = load_policy(checkpoint)
        elif name not in {"guided", "hover"}:
            raise ValueError(f"Unknown controller {name}")

    def reset(self):
        self.rule_hovers = 0
        self.vetoed_steps = 0
        self.last_record = None
        if self.planner:
            self.planner.reset()

    def act(self, obs):
        if self.rule is not None and np.isfinite(obs).all():
            # Hover like the planner's own fallbacks: no stale warm start, no stale drawn paths.
            if predicted_clearance(obs, np.ones(32, dtype=bool), self.rule[0]) < self.rule[1]:
                self.rule_hovers += 1
                self.planner.last_predictions = None
                self.planner.mean = torch.zeros_like(self.planner.mean)
                self.last_record = {"raw_action": np.zeros(4, dtype=np.float32), "action": np.zeros(4, dtype=np.float32),
                                    "firing": -1, "changed": False, "applied": False, "lead_alarm": float("nan"),
                                    "subgoal": getattr(self, "current_subgoal", None)}
                return np.zeros(4, dtype=np.float32)
        if self.name in MPC_CONTROLLERS:
            raw = self.planner.act(obs)
            alarm = getattr(self.planner, "last_lead_alarm", float("nan"))
            if self.stop_table is not None:
                vetoed, record = veto(raw, obs, self.stop_table, self.config)
            else:
                vetoed, record = raw, {"firing": -1, "changed": False}
            apply = self.name == "mpc+veto" or (self.name == "mpc+lead-veto" and np.isfinite(alarm)
                                                and alarm >= self.lead_threshold)
            final = vetoed if apply else raw
            applied = bool(np.max(np.abs(np.asarray(final, dtype=np.float64) - np.asarray(raw, dtype=np.float64))) > 1e-6)
            self.vetoed_steps += int(applied)
            # The planner's warm start is not reset on a veto: its mean stays its own plan (spec 2.2 task 3).
            self.last_record = {"raw_action": np.array(raw, copy=True), "action": np.array(final, copy=True),
                                "firing": record["firing"], "changed": record["changed"], "applied": applied,
                                "lead_alarm": alarm, "subgoal": getattr(self, "current_subgoal", None)}
            return final
        if self.name in {"ppo", "ppo+subgoal"}:
            normalized = self.normalizer.normalize_obs(obs[None])
            return self.ppo.predict(normalized, deterministic=True)[0][0]
        if self.name in {"policy", "policy+subgoal"}:
            with torch.no_grad():
                return self.policy(normalize(torch.as_tensor(obs[None]), self.mean, self.std, self.clip))[0].numpy().astype(np.float32)
        if self.name == "hover":
            return np.zeros(4, dtype=np.float32)
        return guided_action(obs, self.config)

    def update(self, obs, action, info):
        if self.planner:
            self.planner.observe_transition(obs, action, info["goal_changed"])

    def close(self):
        if self.normalizer:
            self.normalizer.close()


def step_row(controller, episode, layout_id, step, obs, position):
    record = controller.last_record
    raw, action = np.asarray(record["raw_action"], dtype=np.float64), np.asarray(record["action"], dtype=np.float64)
    subgoal = record["subgoal"]
    subgoal = np.full(3, np.nan) if subgoal is None else np.asarray(subgoal, dtype=np.float64)
    position = np.asarray(position, dtype=np.float64)
    row = {"controller": controller.name, "episode": int(episode), "layout_id": int(layout_id), "step": int(step)}
    row.update({f"raw_a{index}": float(raw[index]) for index in range(4)})
    row.update({f"a{index}": float(action[index]) for index in range(4)})
    row.update({"firing": int(record["firing"]), "changed": bool(record["changed"]), "applied": bool(record["applied"]),
                "lead_alarm": float(record["lead_alarm"]), "subgoal_x": float(subgoal[0]),
                "subgoal_y": float(subgoal[1]), "subgoal_z": float(subgoal[2]), "min_range": float(np.min(obs[:32])),
                "x": float(position[0]), "y": float(position[1]), "z": float(position[2])})
    return row


def run_episode(env, controller, seed, video=None, realtime=False, steps=None, step_rows=None, episode=0):
    import imageio.v2 as imageio
    obs, info = env.reset(seed=seed)
    env.controller_label = {"guided": "Scripted guidance", "mpc": "Learned GRU + MPC", "mpc+rule": "Learned GRU + MPC + range rule", "ppo": "PPO policy", "hover": "Hover check",
                            "mpc+subgoal": "Learned GRU + MPC + route subgoals", "mpc+veto": "Learned GRU + MPC + veto",
                            "mpc+lead-veto": "Learned GRU + MPC + lead-gated veto",
                            "ppo+subgoal": "PPO policy + route subgoals", "policy": "BPTT policy", "policy+subgoal": "BPTT policy + route subgoals"}[controller.name]
    controller.reset()
    latencies = []
    rewards = 0.
    if steps is not None:
        for key in STEP_KEYS:
            steps[key] = []
    writer = imageio.get_writer(str(video), fps=env.config.navigation_hz) if video else None
    if writer:
        writer.append_data(env.render())
    try:
        for step in range(env.config.max_steps):
            tick = time.perf_counter()
            if hasattr(controller, "set_context"):
                controller.set_context(env, info)
            action = controller.act(obs)
            latencies.append((time.perf_counter() - tick) * 1000)
            if controller.planner:
                predictions = controller.planner.last_predictions
                if predictions is not None:
                    # True goal position is used only for visualization.
                    goal = env.goals[env.goal_index]
                    paths = goal - predictions[..., 41:44]
                    starts = np.broadcast_to(info["position"], (len(paths), 1, 3))
                    env.set_candidate_paths(np.concatenate([starts, paths], axis=1))
                else:
                    env.set_candidate_paths([])
            position = np.array(info["position"], dtype=np.float64, copy=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            if step_rows is not None and controller.last_record is not None:
                step_rows.append(step_row(controller, episode, seed, step, obs, position))
            if steps is not None:
                values = [obs, np.clip(np.asarray(action, dtype=np.float32), -1, 1), info["model_next_observation"],
                          info["collision"], terminated, truncated, info["goal_changed"], info["goal_progress"],
                          info["sensor_validity"]]
                for key, value in zip(STEP_KEYS, values):
                    steps[key].append(value)
            controller.update(obs, action, info)
            obs = next_obs
            rewards += reward
            if writer:
                writer.append_data(env.render())
            if realtime:
                time.sleep(max(0, 1 / env.config.navigation_hz - (time.perf_counter() - tick)))
            if terminated or truncated:
                break
    finally:
        if writer:
            writer.close()
    row = {"controller": controller.name, "layout_id": seed, "success": bool(info["is_success"]),
           "collision": bool(info["collision"]), "timeout": bool(truncated),
           "waypoints_reached": info["waypoints_reached"], "path_length_m": info["path_length"],
           "duration_s": info["elapsed_seconds"], "return": rewards,
           "latency_mean_ms": float(np.mean(latencies)), "latency_p95_ms": float(np.percentile(latencies, 95)),
           "deadline_miss_fraction": float(np.mean(np.array(latencies) > 1000 / env.config.navigation_hz)),
           "fallbacks": controller.planner.fallbacks if controller.planner else 0,
           "fallbacks_no_valid": controller.planner.fallback_reasons["no_valid_candidate"] if controller.planner else 0,
           "fallbacks_risk": controller.planner.fallback_reasons["risk_above_threshold"] if controller.planner else 0,
           "fallbacks_non_finite": controller.planner.fallback_reasons["non_finite_observation"] if controller.planner else 0,
           "training_transitions": controller.training_transitions,
           "rule_hovers": getattr(controller, "rule_hovers", 0), "vetoed_steps": getattr(controller, "vetoed_steps", 0)}
    if controller.planner is not None and "quorum_rescue" in controller.planner.fallback_reasons:
        row["quorum_rescues"] = controller.planner.fallback_reasons["quorum_rescue"]
    if controller.planner is not None and "best_mean" in controller.planner.fallback_reasons:
        row["best_mean_picks"] = controller.planner.fallback_reasons["best_mean"]
    return row, np.asarray(env.trajectory)


class EpisodeLog:
    """Stores controller-flown episodes in the collect schema, with a schema 3 manifest."""

    def __init__(self, root, split, config, pilot, seed=0, layout_offset=0, requested_transitions=None):
        self.directory = Path(root) / split
        self.directory.mkdir(parents=True, exist_ok=True)
        if list(self.directory.glob("episode-*.npz")):
            raise ValueError(f"{self.directory} already contains episodes. Use a fresh data directory.")
        self.split, self.config, self.pilot = split, config, pilot
        self.seed, self.layout_offset, self.requested_transitions = seed, layout_offset, requested_transitions
        self.transitions = self.episodes = self.collisions = self.successes = self.timeouts = 0
        self.first = self.last = None
        self.started = time.perf_counter()

    def add(self, env, steps, row):
        save_episode(self.directory / f"episode-{self.episodes:06d}.npz", steps, env, row["layout_id"], self.pilot)
        self.episodes += 1
        self.transitions += len(steps["actions"])
        self.collisions += int(row["collision"])
        self.successes += int(row["success"])
        self.timeouts += int(row["timeout"])
        if self.first is None:
            self.first = row["layout_id"]
        self.last = row["layout_id"]

    def close(self, complete):
        manifest = {"schema_version": 3, "split": self.split, "env_config": config_dict(self.config),
                    "seed": self.seed, "layout_offset": self.layout_offset, "pilot": self.pilot,
                    "transitions": self.transitions, "requested_transitions": self.requested_transitions,
                    "episodes": self.episodes, "collision_episodes": self.collisions,
                    "success_episodes": self.successes, "timeout_episodes": self.timeouts,
                    "transitions_by_pilot": {self.pilot: self.transitions} if self.episodes else {},
                    "seconds": time.perf_counter() - self.started,
                    "mix": {"pilots": [[self.pilot, 1.0]], "scenario": self.config.scenario,
                            "layout_ranges": [[self.first, self.last]] if self.episodes else []},
                    "eval_only": self.split == "test", "complete": bool(complete),
                    "note": "Episodes flown by an evaluate/demo controller; complete episodes, count may exceed the requested budget."}
        save_json(self.directory / "manifest.json", manifest)
        return manifest


def evaluate(config, output, controllers, world=None, ppo=None, mpc_config=None, episodes=30, seed=0,
             split="test", layout_offset=0, log_episodes=None, log_transitions=None, allow_reserved=False,
             uncalibrated=False, ensemble_config=None, disagreement_weight=0.0, rule_lead=None, rule_clearance=None,
             stop_table=None, lead_threshold=None, step_log=False, validity_stats=False, policy=None):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if log_episodes is not None and len(controllers) != 1:
        raise ValueError("log_episodes needs exactly one controller")
    if log_transitions is not None and log_episodes is None:
        raise ValueError("log_transitions requires log_episodes")
    if log_transitions is not None and log_transitions < 1:
        raise ValueError("log_transitions must be positive")
    if step_log and stop_table is None:
        raise ValueError("step_log needs stop_table")
    if validity_stats and (len(controllers) != 1 or controllers[0] not in MPC_CONTROLLERS):
        raise ValueError("validity_stats needs exactly one MPC controller")
    if mpc_config is not None and len(controllers) != 1 and (
            mpc_config.valid_quorum is not None or mpc_config.fallback_action != "hover"):
        raise ValueError("valid_quorum and fallback_action need exactly one controller")
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    log = None
    if log_episodes is not None:
        log = EpisodeLog(log_episodes, split, config, controllers[0], seed, layout_offset, log_transitions)
    rows, paths, scene, mpc_planner, privileged, lead = [], {}, None, None, None, None
    step_rows = [] if step_log else None
    validity, validity_members = ([] if validity_stats else None), 0
    complete = False
    try:
        env = DreamNavEnv(config)
        try:
            for name in controllers:
                if name in MPC_CONTROLLERS:
                    options = dict(uncalibrated=uncalibrated, ensemble_config=ensemble_config,
                                   disagreement_weight=disagreement_weight, rule_lead=rule_lead,
                                   rule_clearance=rule_clearance, stop_table=stop_table, lead_threshold=lead_threshold)
                    if name == "mpc+subgoal":
                        from .route_subgoals import RouteSubgoalController
                        controller = RouteSubgoalController(name, config, world, mpc_config, seed, **options)
                    else:
                        controller = Controller(name, config, world, mpc_config, seed, **options)
                    mpc_planner = controller.mpc_planner
                    privileged = list(controller.privileged)
                    if validity is not None:
                        controller.planner.validity_rows = []
                        validity_members = len(controller.planner.models)
                    if name == "mpc+lead-veto":
                        lead = {"threshold": float(lead_threshold), "lead_a": controller.lead_a, "lead_b": controller.lead_b}
                elif name in {"ppo+subgoal", "policy+subgoal"}:
                    from .route_subgoals import SubgoalPolicyController
                    controller = SubgoalPolicyController(name, config, ppo if name.startswith("ppo") else policy,
                                                         mpc_config, seed)
                    privileged = list(controller.privileged)
                elif name == "policy":
                    controller = Controller(name, config, policy, mpc_config, seed)
                else:
                    controller = Controller(name, config, ppo, mpc_config, seed)
                try:
                    for episode in range(episodes):
                        layout_id = layout_seed(split, layout_offset + seed + episode)
                        if not allow_reserved:
                            try:
                                check_not_reserved(layout_id)
                            except ValueError as error:
                                raise ValueError(f"{error} Pass --allow-reserved (allow_reserved=True) to fly it on purpose.") from None
                        steps = {} if log is not None else None
                        row, path = run_episode(env, controller, layout_id, steps=steps, step_rows=step_rows, episode=episode)
                        if validity is not None:
                            validity += [{"episode": episode, "layout_id": layout_id} | item
                                         for item in controller.planner.validity_rows]
                            controller.planner.validity_rows.clear()
                        if log is not None:
                            log.add(env, steps, row)
                        rows.append(row)
                        paths[f"{name}_{episode}"] = path
                        if scene is None:
                            scene = {"layout_id": row["layout_id"], "goals": env.goals.tolist(),
                                     "obstacles": [{"center": center.tolist(), "half_extents": half.tolist()}
                                                   for center, half in env.obstacles]}
                        print(json.dumps(row), flush=True)
                        if log is not None and log_transitions is not None and log.transitions >= log_transitions:
                            break
                finally:
                    controller.close()
        finally:
            env.close()
        complete = True
    finally:
        if log is not None:
            log.close(complete)
    with (output / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if step_rows is not None:
        with (output / "steps.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=STEP_COLUMNS)
            writer.writeheader()
            writer.writerows(step_rows)
    if validity is not None:
        from .planner import validity_columns
        with (output / "validity.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["episode", "layout_id"] + validity_columns(validity_members))
            writer.writeheader()
            writer.writerows(validity)
    np.savez_compressed(output / "trajectories.npz", **paths)
    save_json(output / "first_course.json", scene)
    summaries = {}
    for name in controllers:
        subset = [row for row in rows if row["controller"] == name]
        successes = [row for row in subset if row["success"]]
        summaries[name] = {"episodes": len(subset), "success_rate": float(np.mean([r["success"] for r in subset])),
                           "collision_rate": float(np.mean([r["collision"] for r in subset])),
                           "mean_waypoints": float(np.mean([r["waypoints_reached"] for r in subset])),
                           "mean_latency_ms": float(np.mean([r["latency_mean_ms"] for r in subset])),
                           "mean_path_length_success_m": float(np.mean([r["path_length_m"] for r in successes])) if successes else None,
                           "mean_duration_success_s": float(np.mean([r["duration_s"] for r in successes])) if successes else None,
                           "training_transitions": subset[0]["training_transitions"]}
    worlds = [] if world is None else [str(path) for path in world] if isinstance(world, (list, tuple)) else [str(world)]
    result = {"env_config": config_dict(config), "mpc_config": config_dict(mpc_config) if mpc_config else None,
              "mpc_planner": mpc_planner,
              "rule": {"lead": int(rule_lead), "clearance": float(rule_clearance)} if "mpc+rule" in controllers else None,
              "arm": controllers[0] if len(controllers) == 1 else None, "privileged": privileged,
              "checkpoint_sha256": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in worlds},
              "veto": {"stop_table": str(stop_table), "stop_table_sha256": hashlib.sha256(Path(stop_table).read_bytes()).hexdigest(),
                       "margin": MARGIN} if stop_table is not None else None,
              "lead": lead,
              "split": split, "layout_seed_start": layout_seed(split, layout_offset + seed), "controllers": summaries,
              "note": "One checkpoint/training seed per controller; repeat for training-seed dispersion. Timing excludes rendering."}
    save_json(output / "summary.json", result)
    plt = plotting()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric, label in zip(axes, ["success_rate", "collision_rate", "mean_latency_ms"],
                                ["Mission success rate", "Collision rate", "Mean decision latency (ms)"]):
        ax.bar(controllers, [summaries[n][metric] for n in controllers], color=["#228be6", "#12b886", "#fab005", "#868e96"][:len(controllers)])
        ax.set_title(label)
        if metric.endswith("rate"):
            ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    from matplotlib.patches import Rectangle
    for obstacle in scene["obstacles"]:
        center, half = np.asarray(obstacle["center"]), np.asarray(obstacle["half_extents"])
        ax.add_patch(Rectangle(center[:2] - half[:2], 2 * half[0], 2 * half[1], facecolor="#cbd5e1", edgecolor="#64748b"))
    goals = np.asarray(scene["goals"])
    ax.scatter(goals[:, 0], goals[:, 1], marker="*", s=100, color="#087f5b", label="Waypoints", zorder=5)
    for name in controllers:
        path = paths[f"{name}_0"]
        ax.plot(path[:, 0], path[:, 1], label=name)
    ax.set(xlabel="World x (m)", ylabel="World y (m)", title="First held-out course: top view", xlim=(-4, 4), ylim=(-3, 3))
    ax.legend()
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output / "trajectories.png", dpi=150)
    plt.close(fig)
    return result


def ece(probs, labels, bins=10):
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    indices = np.minimum((probs * bins).astype(int), bins - 1)
    total = 0.
    for index in range(bins):
        mask = indices == index
        count = int(mask.sum())
        if count:
            total += (count / len(probs)) * abs(float(probs[mask].mean()) - float(labels[mask].mean()))
    return float(total)


def reliability(probs, labels, bins=10):
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=float)
    indices = np.minimum((probs * bins).astype(int), bins - 1)
    rows = []
    for index in range(bins):
        mask = indices == index
        count = int(mask.sum())
        if count:
            rows.append({"bin": index, "count": count, "mean_probability": float(probs[mask].mean()),
                         "positive_fraction": float(labels[mask].mean())})
        else:
            rows.append({"bin": index, "count": 0, "mean_probability": None, "positive_fraction": None})
    return rows


@torch.inference_mode()
def evaluate_world(checkpoint, data_dir, output, split="test", max_windows=256):
    if split == "train":
        raise ValueError("Forecast evaluation requires val or test data.")
    if max_windows < 0:
        raise ValueError("max_windows must be zero or positive")
    torch.set_num_threads(1)
    model, metadata = load_world_model(checkpoint)
    a, b, risk_threshold = checkpoint_calibration(metadata)
    directories = list(data_dir) if isinstance(data_dir, (list, tuple)) else [data_dir]
    episodes = []
    for directory in directories:
        manifest = json.loads((Path(directory) / split / "manifest.json").read_text())
        validate_config(metadata["env_config"], EnvConfig(**manifest["env_config"]))
        episodes.extend(read_episodes(Path(directory) / split))
    ids = {int(ep["layout_id"]) for ep in episodes}
    if ids & set(metadata["train_layout_ids"]):
        raise ValueError("Forecast evaluation data overlap the training layouts.")
    if split == "test" and ids & set(metadata["val_layout_ids"]):
        raise ValueError("Test data overlap validation layouts used for checkpoint selection.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = {h: [] for h in [1, 5, 10, 20]}
    example = None
    candidates = [(i, begin, start) for i, ep in enumerate(episodes)
                  for begin, end in segments(ep) for start in range(begin, end - 19, 20)]
    if not candidates:
        raise ValueError("Forecast evaluation needs at least one 20-step segment without a goal switch.")
    permutation = np.random.default_rng(0).permutation(len(candidates))
    chosen = permutation if max_windows == 0 else permutation[:max_windows]
    windows = len(chosen)
    # Use matched windows to avoid survivor bias across horizons.
    for index in chosen:
        ep_index, begin, start = candidates[index]
        ep = episodes[ep_index]
        obs = torch.as_tensor(ep["observations"], dtype=torch.float32)
        actions = torch.as_tensor(ep["actions"], dtype=torch.float32)
        target = torch.as_tensor(ep["next_observations"], dtype=torch.float32)
        hidden = None
        if start > begin:
            _, _, hidden = model(obs[None, max(begin, start - 32):start], actions[None, max(begin, start - 32):start])
        current = obs[start:start + 1]
        predicted = []
        for k in range(20):
            current, logits, hidden = model.step(current, actions[start + k:start + k + 1], hidden)
            predicted.append(current[0].numpy())
            if k + 1 in records:
                truth = target[start + k]
                error = prediction_difference(current[0], truth)
                persistence = prediction_difference(obs[start], truth)
                valid_rays = torch.as_tensor(ep["sensor_validity"][start + k], dtype=torch.bool)
                lidar_mse = float(error[:32][valid_rays].square().mean()) if valid_rays.any() else None
                records[k + 1].append({"state_normalized_mse": float((error[32:] / model.std[32:]).square().mean()),
                                       "lidar_mse": lidar_mse,
                                       "persistence_state_normalized_mse": float((persistence[32:] / model.std[32:]).square().mean()),
                                       "persistence_lidar_mse": float(persistence[:32][valid_rays].square().mean()) if valid_rays.any() else None,
                                       "velocity_mse": float(error[32:35].square().mean()),
                                       "persistence_velocity_mse": float(persistence[32:35].square().mean()),
                                       "attitude_mse": float(error[35:38].square().mean()),
                                       "persistence_attitude_mse": float(persistence[35:38].square().mean()),
                                       "goal_offset_mse": float(error[41:44].square().mean()),
                                       "persistence_goal_offset_mse": float(persistence[41:44].square().mean()),
                                       "collision_probability": float(collision_probability(logits)),
                                       "calibrated_collision_probability": float(collision_probability(logits, a, b)),
                                       "collision_label": float(ep["collisions"][start + k])})
        if example is None:
            example = (np.asarray(predicted), target[start:start + 20].numpy())
    summary = {}
    for horizon, values in records.items():
        if not values:
            continue
        probs = np.array([v["collision_probability"] for v in values])
        labels = np.array([v["collision_label"] for v in values])
        calibrated = np.array([v["calibrated_collision_probability"] for v in values])
        predicted_positive = probs >= .5
        tp = int((predicted_positive & (labels == 1)).sum())
        calibrated_positive = calibrated >= .5
        calibrated_tp = int((calibrated_positive & (labels == 1)).sum())
        summary[str(horizon)] = {"samples": len(values), "collision_positives": int(labels.sum()),
                                 "collision_brier_score": float(np.square(probs - labels).mean()),
                                 "collision_recall_at_0.5": float(((probs >= .5) & (labels == 1)).sum() / labels.sum()) if labels.sum() else None,
                                 "collision_precision_at_0.5": float(tp / int(predicted_positive.sum())) if predicted_positive.any() else None,
                                 "calibrated_collision_brier_score": float(np.square(calibrated - labels).mean()),
                                 "calibrated_collision_recall_at_0.5": float(calibrated_tp / int(labels.sum())) if labels.any() else None,
                                 "calibrated_collision_precision_at_0.5": float(calibrated_tp / int(calibrated_positive.sum())) if calibrated_positive.any() else None}
        for key in ["state_normalized_mse", "lidar_mse", "persistence_state_normalized_mse", "persistence_lidar_mse",
                    "velocity_mse", "persistence_velocity_mse", "attitude_mse", "persistence_attitude_mse",
                    "goal_offset_mse", "persistence_goal_offset_mse"]:
            numbers = [v[key] for v in values if v[key] is not None]
            summary[str(horizon)][key.replace("mse", "rmse")] = float(np.sqrt(np.mean(numbers))) if numbers else None
    # Count all collisions, including those outside sampled windows.
    all_probs, calibrated_probs, all_labels = [], [], []
    for ep in episodes:
        for begin, end in segments(ep):
            hidden = None
            for start in range(begin, end, 128):
                stop = min(start + 128, end)
                _, logits, hidden = model(torch.tensor(ep["observations"][None, start:stop], dtype=torch.float32),
                                          torch.tensor(ep["actions"][None, start:stop], dtype=torch.float32), hidden)
                all_probs.extend(collision_probability(logits).flatten().tolist())
                calibrated_probs.extend(collision_probability(logits, a, b).flatten().tolist())
                all_labels.extend(ep["collisions"][start:stop].tolist())
    probs, labels = np.asarray(all_probs), np.asarray(all_labels, dtype=bool)
    calibrated = np.asarray(calibrated_probs)
    predicted_positive = probs >= .5
    tp = int((predicted_positive & labels).sum())
    diagnostics = {"transitions": len(labels), "positive_transitions": int(labels.sum()),
                   "brier_score": float(np.square(probs - labels).mean()),
                   "recall_at_0.5": tp / int(labels.sum()) if labels.any() else None,
                   "precision_at_0.5": tp / int(predicted_positive.sum()) if predicted_positive.any() else None,
                   "base_rate_brier_score": float(labels.mean() * (1 - labels.mean())),
                   "ece": float(ece(probs, labels))}
    calibrated_predicted = calibrated >= .5
    calibrated_tp = int((calibrated_predicted & labels).sum())
    if risk_threshold is None:
        threshold_recall = threshold_precision = None
    else:
        above = calibrated > risk_threshold
        above_tp = int((above & labels).sum())
        threshold_recall = above_tp / int(labels.sum()) if labels.any() else None
        threshold_precision = above_tp / int(above.sum()) if above.any() else None
    calibrated_block = {"present": "collision_a" in metadata,
                        "collision_a": float(a), "collision_b": float(b),
                        "risk_threshold": float(risk_threshold) if risk_threshold is not None else None,
                        "one_step_collision_all_transitions": {
                            "brier_score": float(np.square(calibrated - labels).mean()),
                            "recall_at_0.5": calibrated_tp / int(labels.sum()) if labels.any() else None,
                            "precision_at_0.5": calibrated_tp / int(calibrated_predicted.sum()) if calibrated_predicted.any() else None,
                            "ece": float(ece(calibrated, labels)),
                            "base_rate_brier_score": float(labels.mean() * (1 - labels.mean())),
                            "recall_at_risk_threshold": threshold_recall,
                            "precision_at_risk_threshold": threshold_precision}}
    reliability_table = {"uncalibrated": reliability(probs, labels), "calibrated": reliability(calibrated, labels)}
    save_json(output / "forecast.json", {"split": split, "data": [str(d) for d in directories], "windows": windows,
                                          "horizons": summary,
                                          "sampling": "Fixed seed 0; same uniformly sampled 20-step windows at every horizon",
                                          "one_step_collision_all_transitions": diagnostics,
                                          "calibrated": calibrated_block, "reliability": reliability_table})
    plt = plotting()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    hs = [int(h) for h in summary]
    for ax, key, title in zip(axes, ["state_normalized_rmse", "lidar_rmse"], ["State error (normalized)", "LiDAR error (m)"]):
        ax.plot(hs, [summary[str(h)][key] for h in hs], "o-", label="GRU")
        ax.plot(hs, [summary[str(h)]["persistence_" + key] for h in hs], "o--", label="Persistence")
        ax.set(xlabel="Open-loop steps", ylabel="RMSE", title=title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "forecast.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name in zip(axes, ["uncalibrated", "calibrated"]):
        rows = [row for row in reliability_table[name] if row["count"]]
        ax.plot([row["mean_probability"] for row in rows], [row["positive_fraction"] for row in rows],
                "o-", label="Binned")
        ax.plot([0, 1], [0, 1], "--", color="#868e96", label="Perfectly calibrated")
        ax.set(xlabel="Mean probability", ylabel="Positive fraction", title=f"{name.capitalize()} collision reliability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "reliability.png", dpi=150)
    plt.close(fig)
    if example:
        prediction, truth = example
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(truth[:, 41], label="Actual")
        axes[0].plot(prediction[:, 41], label="Predicted")
        axes[0].set_title("Goal displacement x (m)")
        axes[1].plot(truth[:, :32].mean(-1), label="Actual")
        axes[1].plot(prediction[:, :32].mean(-1), label="Predicted")
        axes[1].set_title("Mean LiDAR range (m)")
        for ax in axes:
            ax.set_xlabel("Open-loop step")
            ax.legend()
        fig.tight_layout()
        fig.savefig(output / "forecast_example.png", dpi=150)
        plt.close(fig)
    return summary
