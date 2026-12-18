import argparse
import json
import os
import sys
import time
from pathlib import Path

from .config import EnvConfig, MPCConfig, layout_seed, save_json


def environment_args(parser):
    parser.add_argument("--scenario", choices=["empty", "sparse", "dense", "challenge"], default="sparse")
    parser.add_argument("--waypoints", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=600)


def planner_args(parser):
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--elites", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--uncalibrated", action="store_true")
    parser.add_argument("--ensemble-config")
    parser.add_argument("--disagreement-weight", type=float, default=0.0)
    parser.add_argument("--collision-weight", type=float, default=None)
    parser.add_argument("--valid-quorum", type=int, default=None)
    parser.add_argument("--fallback-action", default="hover")


def main():
    try:
        return _main()
    except KeyboardInterrupt:
        print("\nDreamNav stopped (Ctrl+C).", file=sys.stderr, flush=True)
        return 130


def _main():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/dreamnav-matplotlib")
    parser = argparse.ArgumentParser(description="DreamNav: simulation, world models, MPC and PPO")
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect", help="Generate complete flight episodes")
    environment_args(collect)
    collect.add_argument("--data", default="data/flights")
    collect.add_argument("--split", choices=["train", "val", "test"], default="train")
    collect.add_argument("--transitions", type=int, default=200_000)
    collect.add_argument("--seed", type=int, default=0)
    collect.add_argument("--pilots", default=None)
    collect.add_argument("--eval-only", action="store_true")
    train = sub.add_parser("train-world", help="Train a GRU dynamics model")
    train.add_argument("--data", nargs="+", default=["data/flights"])
    train.add_argument("--train-transitions", nargs="+", type=int, default=None)
    train.add_argument("--val-data", nargs="+", default=None)
    train.add_argument("--output", default="runs/world")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--sequence-length", type=int, default=32)
    train.add_argument("--rollout-steps", type=int, default=5)
    train.add_argument("--rollout-burn", type=int, default=None)
    train.add_argument("--device", default="cpu")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--patience", type=int, default=None)
    train.add_argument("--lead-steps", type=int, default=None)
    train.add_argument("--architecture", choices=["gru", "transformer"], default="gru")
    train.add_argument("--d-model", type=int, default=64)
    train.add_argument("--layers", type=int, default=2)
    train.add_argument("--heads", type=int, default=4)
    train.add_argument("--feedforward", type=int, default=128)
    train.add_argument("--context", type=int, default=32)
    ppo = sub.add_parser("train-ppo", help="Train the matched PPO baseline")
    environment_args(ppo)
    ppo.add_argument("--output", default="runs/ppo")
    ppo.add_argument("--transitions", type=int, default=200_000)
    ppo.add_argument("--envs", type=int, default=4)
    ppo.add_argument("--seed", type=int, default=0)
    forecasts = sub.add_parser("eval-world", help="Evaluate 1/5/10/20-step prediction errors")
    forecasts.add_argument("--world", required=True)
    forecasts.add_argument("--data", nargs="+", default=["data/flights"])
    forecasts.add_argument("--output", default="runs/forecasts")
    forecasts.add_argument("--split", choices=["val", "test"], default="test")
    forecasts.add_argument("--max-windows", type=int, default=256)
    evaluation = sub.add_parser("evaluate", help="Compare controllers on identical held-out courses")
    environment_args(evaluation)
    planner_args(evaluation)
    evaluation.add_argument("--controllers", nargs="+", choices=["guided", "hover", "mpc", "mpc+rule", "mpc+subgoal", "mpc+veto", "mpc+lead-veto", "ppo", "ppo+subgoal", "policy", "policy+subgoal"], default=["mpc", "ppo"])
    evaluation.add_argument("--world", nargs="+")
    evaluation.add_argument("--ppo")
    evaluation.add_argument("--policy")
    evaluation.add_argument("--output", default="runs/evaluation")
    evaluation.add_argument("--episodes", type=int, default=30)
    evaluation.add_argument("--seed", type=int, default=0)
    evaluation.add_argument("--split", choices=["train", "val", "test"], default="test")
    evaluation.add_argument("--layout-offset", type=int, default=0)
    evaluation.add_argument("--log-episodes")
    evaluation.add_argument("--log-transitions", type=int, default=None)
    evaluation.add_argument("--allow-reserved", action="store_true")
    evaluation.add_argument("--rule-lead", type=int)
    evaluation.add_argument("--rule-clearance", type=float)
    evaluation.add_argument("--stop-table", type=Path)
    evaluation.add_argument("--lead-threshold", type=float)
    evaluation.add_argument("--step-log", action="store_true")
    evaluation.add_argument("--validity-stats", action="store_true")
    demo = sub.add_parser("demo", help="Run a visible flight or export an annotated video")
    environment_args(demo)
    planner_args(demo)
    demo.add_argument("--controller", choices=["guided", "hover", "mpc", "ppo"], default="guided")
    demo.add_argument("--world", nargs="+")
    demo.add_argument("--ppo")
    demo.add_argument("--gui", action="store_true")
    demo.add_argument("--video", help="Output .mp4 file; no GUI required")
    demo.add_argument("--output", default="runs/demo")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--log-episodes")
    benchmark = sub.add_parser("benchmark-training", help="Compare PPO training with and without online GRU imagination")
    environment_args(benchmark)
    benchmark.set_defaults(max_steps=200)
    benchmark.add_argument("--output", required=True, help="Fresh output directory")
    benchmark.add_argument("--transitions", type=int, default=65_536, help="Simulator transition budget per run")
    benchmark.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    benchmark.add_argument("--envs", type=int, default=4)
    benchmark.add_argument("--eval-every", type=int, default=8192)
    benchmark.add_argument("--val-episodes", type=int, default=10)
    benchmark.add_argument("--test-episodes", type=int, default=30)
    benchmark.add_argument("--horizon", dest="imagination_horizon", type=int, default=5)
    benchmark.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="PyTorch device; physics stays on CPU")
    smoke = sub.add_parser("smoke", help="Small end-to-end integration run, not a performance benchmark")
    smoke.add_argument("--output", default="runs/smoke")
    check = sub.add_parser("check-data", help="Validate a collected dataset")
    check.add_argument("--data", default="data/flights")
    stats = sub.add_parser("data-stats", help="Summarise a collected dataset split")
    stats.add_argument("--data", default="data/flights")
    stats.add_argument("--split", choices=["train", "val", "test"], default="train")
    stats.add_argument("--output")
    calibrate = sub.add_parser("calibrate", help="Platt-calibrate the world model's one-step collision logits")
    source = calibrate.add_mutually_exclusive_group(required=True)
    source.add_argument("--world", help="Uncalibrated world checkpoint to calibrate")
    source.add_argument("--ensemble", nargs="+", help="Two or more calibrated world checkpoints")
    calibrate.add_argument("--data", nargs="+", required=True)
    calibrate.add_argument("--output", required=True)
    calibrate.add_argument("--regime", choices=["teacher", "planner"], default="teacher",
                           help="Calibrate on teacher-forced one-step logits (default) or on the planner's imagined steps")
    calibrate.add_argument("--dedupe", action="store_true",
                           help="Planner regime: weight each real transition once (1 / number of anchors that contain it)")
    replay = sub.add_parser("dream-replay", help="D0: replay logged actions inside the world model")
    environment_args(replay)
    replay.add_argument("--world", required=True)
    replay.add_argument("--data", nargs="+", required=True)
    replay.add_argument("--windows", type=int, default=2000)
    replay.add_argument("--seed", type=int, default=0)
    replay.add_argument("--device", default="cuda")
    replay.add_argument("--no-subgoal", action="store_true")
    replay.add_argument("--output", required=True)
    progress = sub.add_parser("goal-progress", help="Goal-progress metric gp for flight directories")
    progress.add_argument("directories", nargs="+")
    speed_parser = sub.add_parser("train-speed", help="Phase 12: timed-checkpoint PPO (P-sim or P-wm)")
    environment_args(speed_parser)
    speed_parser.add_argument("--arm", choices=["p-sim", "p-wm"], required=True)
    speed_parser.add_argument("--world", required=True)
    speed_parser.add_argument("--data", nargs="+", default=[])
    speed_parser.add_argument("--seed", type=int, default=0)
    speed_parser.add_argument("--output", required=True)
    speed_parser.add_argument("--no-subgoal", action="store_true")
    speed_parser.add_argument("--budget-seconds", type=float, default=None)
    speed_parser.add_argument("--budget-transitions", type=int, default=None)
    speed_parser.add_argument("--n-envs", type=int, default=None)
    speed_parser.add_argument("--n-steps", type=int, default=None)
    speed_parser.add_argument("--device", default="cuda")
    speed_parser.add_argument("--every", type=int, default=None)
    speed_parser.add_argument("--grid", nargs="+", type=float, default=None)
    throughput_parser = sub.add_parser("throughput", help="Phase 12: env-step throughput probe (P-sim or P-wm)")
    environment_args(throughput_parser)
    throughput_parser.add_argument("--arm", choices=["p-sim", "p-wm"], required=True)
    throughput_parser.add_argument("--world", default=None)
    throughput_parser.add_argument("--data", nargs="+", default=[])
    throughput_parser.add_argument("--n-envs", type=int, default=None)
    throughput_parser.add_argument("--device", default="cuda")
    throughput_parser.add_argument("--no-subgoal", action="store_true")
    throughput_parser.add_argument("--output", required=True)
    bptt_parser = sub.add_parser("train-bptt", help="Phase 12: B-wm policy trained by BPTT through the world model")
    environment_args(bptt_parser)
    bptt_parser.add_argument("--world", required=True)
    bptt_parser.add_argument("--data", nargs="+", default=[])
    bptt_parser.add_argument("--seed", type=int, default=0)
    bptt_parser.add_argument("--output", required=True)
    bptt_parser.add_argument("--no-subgoal", action="store_true")
    bptt_parser.add_argument("--budget-seconds", type=float, default=None)
    bptt_parser.add_argument("--iterations", type=int, default=None)
    bptt_parser.add_argument("--n-envs", type=int, default=1024)
    bptt_parser.add_argument("--n-steps", type=int, default=16)
    bptt_parser.add_argument("--device", default="cuda")
    bptt_parser.add_argument("--grid", nargs="+", type=float, default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    print("Loading PyTorch... Please wait; first startup can take longer.", file=sys.stderr, flush=True)
    import torch
    torch.set_num_threads(1)
    print(f"PyTorch ready ({time.perf_counter() - started:.1f}s). Loading DreamNav...", file=sys.stderr, flush=True)
    try:
        if hasattr(args, "scenario"):
            config = EnvConfig(scenario=args.scenario, waypoints=args.waypoints, max_steps=args.max_steps)
        if hasattr(args, "horizon"):
            mpc = MPCConfig(horizon=args.horizon, candidates=args.candidates, elites=args.elites, iterations=args.iterations,
                            collision_weight=args.collision_weight, valid_quorum=args.valid_quorum,
                            fallback_action=args.fallback_action)
        if args.command == "collect":
            from .data import collect
            result = collect(args.data, config, args.split, args.transitions, args.seed, pilots=args.pilots, eval_only=args.eval_only)
        elif args.command == "train-world":
            from .train import train_world
            result = train_world(args.data, args.output, args.epochs, args.batch_size, args.sequence_length,
                                 args.seed, args.device, args.rollout_steps, args.train_transitions,
                                 val_data=args.val_data, patience=args.patience, lead_steps=args.lead_steps,
                                 rollout_burn=args.rollout_burn,
                                 architecture=args.architecture,
                                 model_config=dict(d_model=args.d_model, layers=args.layers, heads=args.heads,
                                                   feedforward=args.feedforward, context=args.context)
                                 if args.architecture == "transformer" else None)
        elif args.command == "train-ppo":
            from .train import train_ppo
            result = train_ppo(config, args.output, args.transitions, args.seed, args.envs)
        elif args.command == "eval-world":
            from .evaluate import evaluate_world
            result = evaluate_world(args.world, args.data, args.output, args.split, args.max_windows)
        elif args.command == "evaluate":
            from .evaluate import evaluate
            result = evaluate(config, args.output, args.controllers, args.world, args.ppo, mpc, args.episodes, args.seed, args.split,
                              layout_offset=args.layout_offset, log_episodes=args.log_episodes,
                              log_transitions=args.log_transitions, allow_reserved=args.allow_reserved,
                              uncalibrated=args.uncalibrated, ensemble_config=args.ensemble_config,
                              disagreement_weight=args.disagreement_weight,
                              rule_lead=args.rule_lead, rule_clearance=args.rule_clearance,
                              stop_table=args.stop_table, lead_threshold=args.lead_threshold, step_log=args.step_log,
                              validity_stats=args.validity_stats, policy=args.policy)
        elif args.command == "benchmark-training":
            from .benchmark import training_benchmark
            result = training_benchmark(config, args.output, args.transitions, args.seeds, args.envs, args.eval_every,
                                        args.val_episodes, args.test_episodes, args.imagination_horizon, args.device)
        elif args.command == "demo":
            import pybullet as p
            from .env import DreamNavEnv
            from .evaluate import Controller, EpisodeLog, run_episode
            output = Path(args.output)
            output.mkdir(parents=True, exist_ok=True)
            if args.video:
                Path(args.video).parent.mkdir(parents=True, exist_ok=True)
            controller = Controller(args.controller, config, args.world if args.controller == "mpc" else args.ppo, mpc, args.seed,
                                    uncalibrated=args.uncalibrated, ensemble_config=args.ensemble_config,
                                    disagreement_weight=args.disagreement_weight)
            env = DreamNavEnv(config, render_mode="human" if args.gui else "rgb_array")
            try:
                print("Opening simulator window..." if args.gui else "Running simulation...", file=sys.stderr, flush=True)
                steps = {} if args.log_episodes else None
                result, path = run_episode(env, controller, layout_seed("test", args.seed), args.video, args.gui, steps=steps)
                from PIL import Image
                Image.fromarray(env.render()).save(output / "final_frame.png")
                import numpy as np
                np.save(output / "trajectory.npy", path)
                save_json(output / "result.json", result)
                if args.log_episodes:
                    log = EpisodeLog(args.log_episodes, "test", config, args.controller, args.seed)
                    log.add(env, steps, result)
                    log.close(True)
            except p.error:
                if args.gui and env.aviary is not None and not p.isConnected(env.client):
                    print("Simulator disconnected; demo stopped.", file=sys.stderr, flush=True)
                    return 0
                raise
            finally:
                env.close()
                controller.close()
        elif args.command == "check-data":
            from .check import check_data
            result = check_data(args.data)
        elif args.command == "data-stats":
            from .datastats import data_stats
            result = data_stats(args.data, args.split, args.output)
        elif args.command == "calibrate":
            from .calibrate import calibrate as calibrate_world, ensemble_threshold
            if args.world is not None:
                result = calibrate_world(args.world, args.data, args.output, regime=args.regime, dedupe=args.dedupe)
            elif args.dedupe:
                raise ValueError("--dedupe applies to --world only, not to --ensemble.")
            elif args.regime != "teacher":
                raise ValueError("--regime planner applies to --world only, not to --ensemble.")
            else:
                result = ensemble_threshold(args.ensemble, args.data, args.output)
        elif args.command == "dream-replay":
            import hashlib

            from .dream import StartWindows, dream_replay
            from .model import checkpoint_calibration, load_world_model
            replay_started = time.perf_counter()
            world, checkpoint = load_world_model(args.world, args.device)
            calibration = checkpoint_calibration(checkpoint)[:2]
            built = time.perf_counter()
            windows = StartWindows(args.data, subgoal=not args.no_subgoal)
            windows_seconds = time.perf_counter() - built
            result = dream_replay(world, windows, config, n_windows=args.windows, seed=args.seed,
                                  calibration=calibration, subgoal=not args.no_subgoal, device=args.device)
            result.update(world=args.world, world_sha256=hashlib.sha256(Path(args.world).read_bytes()).hexdigest(),
                          windows_seconds=windows_seconds, seconds=time.perf_counter() - replay_started)
            save_json(args.output, result)
        elif args.command == "goal-progress":
            from .goal_progress import flight_gp
            for directory in args.directories:
                for controller, entry in flight_gp(directory).items():
                    print(directory, controller, f"{entry['mean_gp']:.6f}", entry["episodes"], flush=True)
            return 0
        elif args.command == "train-speed":
            from .speed import GRID_MINUTES, train_speed
            result = train_speed(args.arm, config, args.output, args.world, data=args.data, seed=args.seed,
                                 subgoal=not args.no_subgoal, budget_seconds=args.budget_seconds,
                                 budget_transitions=args.budget_transitions, n_envs=args.n_envs,
                                 n_steps=args.n_steps, device=args.device,
                                 grid_minutes=tuple(args.grid) if args.grid else GRID_MINUTES,
                                 every=args.every, started=started)
        elif args.command == "throughput":
            import functools

            from .speed import env_throughput, load_info, make_sim_env
            subgoal = not args.no_subgoal
            if subgoal and config.scenario != "challenge":
                raise ValueError("subgoal throughput needs scenario challenge")
            if args.arm == "p-wm" and not (args.world and args.data):
                raise ValueError("p-wm throughput needs --world and --data")
            torch.set_num_threads(8)
            setup_started = time.perf_counter()
            if args.arm == "p-sim":
                from stable_baselines3.common.vec_env import SubprocVecEnv
                n_envs = args.n_envs or 16
                venv = SubprocVecEnv([functools.partial(make_sim_env, config, 0, i, subgoal) for i in range(n_envs)],
                                     start_method="forkserver")
                sync = None
            else:
                from .dream import DreamVecEnv, StartWindows
                from .model import checkpoint_calibration, load_world_model
                n_envs = args.n_envs or 1024
                world, checkpoint = load_world_model(args.world, args.device)
                venv = DreamVecEnv(world, StartWindows(args.data, subgoal), config, n_envs,
                                   checkpoint_calibration(checkpoint)[:2], subgoal, 100, 0, args.device)
                sync = torch.cuda.synchronize if args.device.startswith("cuda") else None
            setup_seconds = time.perf_counter() - setup_started
            try:
                result = env_throughput(venv, sync=sync)
            finally:
                venv.close()
            result.update(arm=args.arm, scenario=config.scenario, subgoal=subgoal, device=args.device,
                          world=args.world, setup_seconds=setup_seconds, load=load_info())
            save_json(args.output, result)
        elif args.command == "train-bptt":
            from .dream import train_bptt
            from .speed import GRID_MINUTES
            result = train_bptt(config, args.output, args.world, args.data, seed=args.seed,
                                subgoal=not args.no_subgoal, budget_seconds=args.budget_seconds,
                                iterations=args.iterations, n=args.n_envs, horizon=args.n_steps,
                                device=args.device,
                                grid_minutes=tuple(args.grid) if args.grid else GRID_MINUTES, started=started)
        else:
            result = smoke_run(args.output)
        print(json.dumps(result, indent=2), flush=True)
        if args.command == "check-data" and not result["ok"]:
            return 1
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


def smoke_run(output):
    from .data import collect
    from .train import train_world, train_ppo
    from .evaluate import evaluate, evaluate_world
    output = Path(output)
    cfg = EnvConfig(max_steps=100)
    for split, count in [("train", 1200), ("val", 300), ("test", 300)]:
        collect(output / "data", cfg, split, count)
    train_world(output / "data", output / "world", epochs=3, batch_size=16)
    train_ppo(cfg, output / "ppo", transitions=512, n_envs=2)
    evaluate_world(output / "world/world.pt", output / "data", output / "forecasts", max_windows=32)
    result = evaluate(cfg, output / "evaluation", ["guided", "mpc", "ppo"], output / "world/world.pt",
                      output / "ppo/ppo.zip", MPCConfig(horizon=5, candidates=32, elites=8, iterations=2), episodes=2)
    result["purpose"] = "Pipeline integration only. These tiny training budgets do not establish navigation quality."
    save_json(output / "smoke.json", result)
    return result
