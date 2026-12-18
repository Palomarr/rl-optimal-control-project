# DreamNav

DreamNav tests whether a small GRU world model can help train a simulated quadcopter navigation policy faster. It also includes a GRU + CEM-MPC controller that visualizes its predicted paths and a matched PPO baseline. Built with PyBullet, Gymnasium, PyTorch and Stable-Baselines3.

## Quick start

Use Git and Python 3.12. The quick start runs on CPU and uses the included checkpoint.

```bash
git clone https://github.com/nidhish1/rl-optimal-control-project.git
cd rl-optimal-control-project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'

dreamnav demo --controller ppo \
  --ppo runs/training-benchmark/gru-assisted-seed-0/ppo.zip \
  --max-steps 200 --output runs/quickstart --video runs/quickstart/flight.mp4
```

Open `runs/quickstart/flight.mp4` to watch the flight. `runs/quickstart/result.json` records the checkpoints reached, collision status, and flight time. The demo can also open an interactive simulator window with `--gui` in place of `--video runs/quickstart/flight.mp4`.

Run `python -m pytest -q` to check the installation. Use `dreamnav smoke --output "$(mktemp -d)"` for a small end-to-end check of collection, training, and evaluation.

## Compare the original controllers

The MPC demo displays candidate flight paths from the world model. The PPO demo flies the original simulator-trained policy.

```bash
dreamnav demo --controller mpc --world runs/world/world.pt --gui --output /tmp/dreamnav-mpc-demo
dreamnav demo --controller ppo --ppo runs/ppo/ppo.zip --gui --output /tmp/dreamnav-ppo-demo
```

Compare the original controllers on 30 held-out courses.

```bash
dreamnav evaluate --controllers guided mpc ppo --world runs/world/world.pt --ppo runs/ppo/ppo.zip \
  --episodes 30 --output /tmp/dreamnav-navigation
```

Use `--video output.mp4` instead of `--gui` to export a video. Keep the PPO checkpoint, `vecnormalize.pkl` and `training.json` together.

## Benchmark training speed

Run the matched three-seed benchmark in a fresh directory. Both policies train from scratch with the same simulator budget, PPO settings, and evaluation layouts. The assisted policy additionally fits a GRU to recent simulator experience and backpropagates through short imagined rollouts. The benchmark records simulator transitions and training time at the first checkpoint with at least 80% validation success and at most 10% collisions. It checks the selected checkpoint and the final policy on a fixed test split.

```bash
dreamnav benchmark-training --output "$(mktemp -d)"
```

The output includes per-seed checkpoints and curves, a combined CSV, a summary JSON, and a learning-curve plot. The reported training time includes simulator collection, PPO, GRU fitting, and imagined policy updates. It excludes evaluation and checkpoint writes. The simulator is CPU PyBullet. `--device cuda` moves the PyTorch models to CUDA on a suitable host.

The policy in the quick start uses the GRU during training. During flight, the trained actor maps observations directly to commands.

## Train the original controllers

Generate the raw flight data locally. The commands below use a fresh directory for replay data, checkpoints, and forecast plots.

```bash
work_dir=$(mktemp -d)
dreamnav collect --data "$work_dir/flights" --split train --transitions 200000
dreamnav collect --data "$work_dir/flights" --split val --transitions 20000
dreamnav collect --data "$work_dir/flights" --split test --transitions 20000
dreamnav train-world --data "$work_dir/flights" --output "$work_dir/world" --epochs 30
dreamnav train-ppo --output "$work_dir/ppo" --transitions 200000
dreamnav eval-world --data "$work_dir/flights" --world "$work_dir/world/world.pt" \
  --output "$work_dir/forecasts"
```

Two larger local datasets (200,000 / 20,000 / 20,000 transitions) are generated per split and then validated:

```bash
dreamnav collect --data data/flights-local --split train --transitions 200000
dreamnav collect --scenario challenge --data data/flights-challenge --split train --transitions 200000
dreamnav check-data --data data/flights-local
dreamnav check-data --data data/flights-challenge
```

`train-world --data` takes several directories (trained together, validated on the union), and `--train-transitions N` caps the training data per directory at whole episodes. `--train-transitions` also takes one value per `--data` directory (`0` = no cap). With `--val-data DIR...`, the `--data` directories may hold only `train/`, and validation is exactly the `val/` of the `--val-data` directories. Test-split and `eval_only` directories are refused for training and validation.

`dreamnav data-stats --data DIR --split train` summarises one split (outcomes, collisions per 10k transitions, clearance, yaw use, per pilot and per scenario); `--output FILE.json` also writes a Markdown table next to it.

`collect --pilots name:weight,...` sets the pilot mix (`random`, `guided`, `astar` or its alias `route`, `risky`, `yaw`; the default is `random:0.35,guided:0.65` on sparse and `random:0.35,astar:0.65` on challenge). `risky` and `yaw` wrap the scenario's scripted pilot: `risky` flies close to obstacles to produce collisions, `yaw` adds yaw commands. `collect --eval-only` marks a train- or val-split set that must never be trained or validated on; test-split sets are always marked.

`evaluate --controllers mpc --log-episodes DIR` saves the flown episodes as a dataset (exactly one controller; `DIR/<split>/`), `--log-transitions N` stops once N transitions are logged, `--split` picks the layout split and `--layout-offset K` starts at layout index K:

```bash
dreamnav evaluate --controllers mpc --world runs/world-matrix/mixed/seed0/world.pt --split train \
    --layout-offset 120000 --log-episodes data/mpc-train-sparse --log-transitions 50000 --episodes 5000 --output /tmp/mpc-train
```

`evaluate` and `collect` refuse layout ids 2500000–2999999 (reserved for the phase 03 navigation matrix, its pilots and smokes). `evaluate` exits 2 with `... reserved ... Pass --allow-reserved`; that is the guard, not a bug. Every phase 03 command that flies those layouts (`--layout-offset 500000` and up on the test split, or `allow_reserved=True` from Python) needs `--allow-reserved` from this phase on.

Dataset scripts: `scripts/check_ranges.py data --retired data/flights` checks that the layout ranges of all manifests under `data/` stay in their split, are disjoint per scenario, avoid the reserved ids and avoid the ranges promised to a later stage in `data/planned-ranges.json`; `scripts/merge_episodes.py SRC... --output DST` merges split directories of the same pilot mix; `scripts/prescan_layouts.py --split S --start K --count N` finds the first span of N indices on which the challenge generator never fails. Ranges in use: [seed-ranges.md](docs/phases/04-data-and-world-model/seed-ranges.md); measured statistics: [phase 04 results](docs/phases/04-data-and-world-model/results.md).

World-model calibration and ensembles (phase 04 stage W):

```bash
dreamnav calibrate --world runs/world-v2-matrix/mixed+mpc/seed0/world.pt \
    --data data/val-mpc-sparse data/val-mpc-challenge --output /tmp/world-cal.pt
dreamnav calibrate --ensemble runs/world-v2-matrix/mixed+mpc/seed{0,1,2}/world-cal.pt \
    --data data/val-mpc-sparse data/val-mpc-challenge --output /tmp/ensemble.json
dreamnav evaluate --controllers mpc --world runs/world-v2-matrix/mixed+mpc/seed{0,1,2}/world-cal.pt \
    --ensemble-config runs/world-v2-matrix/mixed+mpc/ensemble.json --split train --layout-offset 900500 --episodes 1
```

`calibrate --world` Platt-fits the one-step collision logits of one uncalibrated checkpoint and writes a new checkpoint with `collision_a`, `collision_b` and `risk_threshold`; it refuses a checkpoint that is already calibrated. `calibrate --ensemble` takes two or more calibrated checkpoints and writes an ensemble risk threshold (quantile rule) to a JSON file. `evaluate` and `demo` take several `--world` checkpoints (an ensemble; several need `--ensemble-config`), `--uncalibrated` (ignore the stored calibration) and `--disagreement-weight W` (penalise member disagreement in the planner score; default 0). `train-world --patience N` stops after N epochs without validation improvement and keeps the best epoch; `--lead-steps K` adds a second head trained to predict a collision within K steps. `eval-world --split val|test` picks the split, `--max-windows 0` scores every window (default 256 sampled), and the output adds `one_step_collision_all_transitions` (Brier, base-rate Brier, ECE, reliability bins) and, for a calibrated checkpoint, `calibrated` with `recall_at_risk_threshold` / `precision_at_risk_threshold`.

Stage W scripts: `scripts/lead_time.py` scores lead heads against the range rule and writes the V-L verdict; `scripts/braking.py --data DIR... --output FILE` measures stopping distance per direction on an empty course; `scripts/veto_gate_check.py --astar-data DIR --mpc-data DIR --output FILE` checks the velocity-veto trigger on logged validation episodes. Results: [phase 04 results](docs/phases/04-data-and-world-model/results.md).

Closed-loop arms (phase 05), flown on 75 challenge validation courses:

```bash
dreamnav evaluate --scenario challenge --controllers mpc+veto --world runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt \
    --stop-table runs/phase05/stopping-table.json --step-log --split val --layout-offset 350000 --episodes 75 --output runs/phase05/C
```

`--controllers mpc+subgoal` feeds the planner a subgoal 0.8 m ahead on the map's A* path, measured from the drone's true position; it is a privileged arm (the summary records `privileged`) and is not comparable to controllers that see only the observation. `mpc+veto` limits the commanded velocity towards close LiDAR returns using the stopping table, and needs `--stop-table` (from `scripts/stopping_table.py --output FILE`). `--step-log` writes `steps.csv`, one row per control step; plain `mpc` logs the veto in shadow without applying it. `mpc+lead-veto` and `--lead-threshold` are registered but unfinished: that arm was dropped before its lead calibration was built, and it raises `NotImplementedError`.

Phase 05 scripts: `scripts/stopping_table.py` tables steady speed and stopping distance per direction; `scripts/blind_zone.py --distances ...` reads the facing rays close to a wall; `scripts/nav_compare.py --runs A=DIR B=DIR ... --output FILE` compares runs flown on the same courses (Wilson, Newcombe, exact McNemar, courses lost and prevented); `scripts/step_log_analysis.py --run A=DIR ... --gate-pair A C --output FILE` summarises the step logs (firing and applied vetoes, clearance, gate passes, crash speeds); `scripts/paired_outcomes_figure.py --compare FILE --output PNG` draws each arm's outcome counts beside the baseline. Results: [phase 05](docs/phases/05-closed-loop-fixes/results.md). `scripts/ppo_learning_curves.py --log LABEL=FILE ... --mark N --output PNG` plots PPO training reward against transitions from `train-ppo` logs. The arms were flown once on the reserved test courses: [final confirmation](docs/final-confirmation.md).

Repeat each `collect` with `--split val --transitions 20000` and `--split test --transitions 20000`. `check-data` writes `check.json` in the data directory and exits non-zero on any failure. The `challenge` scenario adds variable room width, gate walls and blockers; its collection pilot follows a stored A* path using the map and the true position, so it is a data collector, not a deployable controller. Measured outcomes: [data generation results](docs/phases/01-data-generation/results.md).

On Windows, run everything in WSL: `pybullet==3.2.7` has no Windows wheel and needs MSVC Build Tools to build natively.

Use `dreamnav --help` for commands and `dreamnav <command> --help` for options.

## Results and report

The original scripted, MPC, and PPO controllers all completed 30/30 held-out missions without collisions. These courses reserve a clear route between waypoints. See the training benchmark for how quickly each PPO variant learned to complete them.

- [Results and limitations](RESULTS.md)
- [Training curves](runs/training-benchmark/learning_curves.png) · [Benchmark data](runs/training-benchmark/learning_curves.csv)
- [Presentation (PowerPoint)](output/presentation/DreamNav.pptx)
- [Preliminary report (PDF)](output/pdf/preliminary_report.pdf) · [LaTeX](report/preliminary_report.tex) · [Overleaf ZIP](output/preliminary_report_latex.zip)
- Demo videos: [GRU-MPC](runs/demo-mpc/mpc.mp4) · [PPO](runs/demo-ppo/ppo.mp4)

Code is in `dreamnav/`, tests in `tests/`, and saved models and results in `runs/`. Raw data and `.venv` are excluded from Git.
