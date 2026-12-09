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

Use `dreamnav --help` for commands and `dreamnav <command> --help` for options.

## Results and report

The original scripted, MPC, and PPO controllers all completed 30/30 held-out missions without collisions. These courses reserve a clear route between waypoints. See the training benchmark for how quickly each PPO variant learned to complete them.

- [Results and limitations](RESULTS.md)
- [Training curves](runs/training-benchmark/learning_curves.png) · [Benchmark data](runs/training-benchmark/learning_curves.csv)
- [Presentation (PowerPoint)](output/presentation/DreamNav.pptx)
- [Preliminary report (PDF)](output/pdf/preliminary_report.pdf) · [LaTeX](report/preliminary_report.tex) · [Overleaf ZIP](output/preliminary_report_latex.zip)
- Demo videos: [GRU-MPC](runs/demo-mpc/mpc.mp4) · [PPO](runs/demo-ppo/ppo.mp4)

Code is in `dreamnav/`, tests in `tests/`, and saved models and results in `runs/`. Raw data and `.venv` are excluded from Git.
