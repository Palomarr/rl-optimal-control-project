# DreamNav results

## Training speed

The training benchmark asks whether a policy reaches the same navigation target with fewer simulator steps or less elapsed training time when it gets gradients from a small GRU. The approach follows SuperMimic's use of fresh simulator data and short differentiable model rollouts. DreamNav uses the imagined gradients as extra actor updates on top of simulator PPO. [SuperMimic paper](https://arxiv.org/abs/2610.28480)

Both methods start from scratch and use the same PPO architecture, optimizer settings, layout seeds, and real transition budget. The assisted arm collects fresh transitions during PPO, fits the GRU from a bounded replay buffer, and updates the actor through five predicted steps rooted in real flight histories. The GRU is held fixed during each actor update. The imagined return scores progress, clearance, smoothness, and predicted collision risk within the current waypoint segment. All validation and test scores come from the physics simulator.

The benchmark measures the first checkpoint with at least 80% mission success and at most 10% collisions on 10 validation courses. It checks that checkpoint, when one exists, and the final checkpoint on 30 separate test courses. Training time includes rollout collection, PPO, world-model fitting, and imagined actor updates. Validation, test evaluation, and checkpoint writes are outside that clock. The measured simulator is CPU PyBullet. A GPU-accelerated comparison would require moving the quadcopter task to a batched simulator and running both methods against the same backend. [Benchmark implementation](dreamnav/benchmark.py) · [Online training loop](dreamnav/imagination.py) · [MuJoCo Warp](https://mujoco.readthedocs.io/en/stable/mjwarp/index.html)

### Measured learning speed

With a cap of **65,536 simulator transitions per run**, GRU-assisted PPO reached the validation target in **three of three seeds**, compared with **one of three** for PPO. Checkpoints were evaluated every 8,192 simulator transitions.

| Training seed | PPO first validation target | GRU-assisted PPO first validation target | PPO final test success | GRU-assisted PPO final test success |
|---:|---:|---:|---:|---:|
| 0 | Missed at cap (102.4 s) | 49,152 steps / 83.9 s | 0/30 | 26/30 |
| 1 | Missed at cap (101.5 s) | 57,344 steps / 95.3 s | 12/30 | 29/30 |
| 2 | 57,344 steps / 88.9 s | 40,960 steps / 68.0 s | 24/30 | 26/30 |

For seed 2, where both methods reached the validation target, assistance used **29% fewer simulator transitions** and **24% less training time**. The early assisted checkpoint for that seed scored 23/30 on the separate test courses with four collisions. Only one of the three assisted first-target checkpoints also met both thresholds on the test split. The observed speed difference measures time to the validation target, and the learning curves show that early success can regress at the next checkpoint.

At the full simulator budget, assisted PPO completed **81/90** test missions with **4 collisions**, versus **36/90** with **5 collisions** for PPO. These totals pool three independent training seeds evaluated on the same 30 layouts. The assisted arms took **110.2 s** on average at the full budget versus **101.8 s** for PPO, about **8% more training time**. The GRU improved policy quality at the same simulator budget in this experiment. The courses preserve a clear route, and the GPU-simulator comparison remains open.

The bundled seed 0 policy completed test layout 2000000 in 9.3 simulated seconds without a collision when loaded through the demo command. [Demo instructions](README.md#quick-start)

[Benchmark summary](runs/training-benchmark/summary.json) · [Learning curves](runs/training-benchmark/learning_curves.png) · [Checkpoint metrics CSV](runs/training-benchmark/learning_curves.csv)

## Original navigation and forecasting experiments

The original experiments cover PyBullet physics and PID, 32-ray local sensing, flight data generation, a GRU world model, CEM-MPC, PPO, matched evaluation, and annotated video exports.

### Navigation

One trained checkpoint per learned controller was evaluated on the same 30 held-out sparse courses, layout IDs 2000000–2000029. Each mission had three waypoints. Model and planner choices were checked on five validation courses before this final comparison.

| Controller | Missions completed | Collisions | Mean completion time | Mean path length | Mean decision latency |
|---|---:|---:|---:|---:|---:|
| Scripted local guidance | 30 / 30 | 0 / 30 | 13.81 s | 7.03 m | 0.052 ms |
| GRU + CEM-MPC | 30 / 30 | 0 / 30 | 8.84 s | 7.67 m | 12.35 ms |
| PPO | 30 / 30 | 0 / 30 | 8.12 s | 8.01 m | 0.077 ms |

Flight times are simulation time. Latencies are local measurements, exclude rendering, and are not an isolated hardware benchmark. Navigation has a 100 ms decision budget. Actual per-episode latency percentiles and deadline misses are in the CSV.

Evidence: [summary](runs/evaluation/summary.json), [episode-level CSV](runs/evaluation/episodes.csv), [comparison chart](runs/evaluation/comparison.png), [trajectories](runs/evaluation/trajectories.png).

### Data and training

- World-model training: **200,056 transitions in 1,534 complete episodes**, including 495 terminal collision events. No external dataset.
- Validation: **20,049 transitions in 148 episodes**, disjoint layouts.
- Forecast test data: **20,010 transitions in 158 episodes**, disjoint layouts.
- GRU: 30 epochs, 32-step windows, five-step recursive training loss, Adam. Validation-selected checkpoint: epoch 24, weighted validation loss 0.2626. Fit time: approximately 85 seconds, excluding data collection.
- PPO: **200,704 simulator transitions**, four environments, approximately 318 seconds. The count rounds up to a complete PPO rollout.
- Both runs used training seed 0. These results do not include variation across independently trained seeds.

The GRU's extra validation simulation data and collection time are reported separately; equal training-transition budgets do not imply equal total compute or total simulator use. Training collection took approximately 283 seconds while other jobs also ran.

Evidence: [data manifest](data/flights/train/manifest.json), [GRU training record](runs/world/training.json), [PPO training record](runs/ppo/training.json), [loss curve](runs/world/loss.png).

#### Data generation (phase 01)

Two further datasets were generated and validated with `dreamnav check-data` (0 failures each); no model reported in this file was trained on them. D-base (`data/flights-local`, default sparse scenario): 200,068 train transitions in 1,529 episodes. D-challenge (`data/flights-challenge`, variable room width, gate walls and blockers): 200,196 train transitions in 1,326 episodes, collected by a map-privileged A* path follower whose noisy episodes succeed 96.9% of the time; the local guided pilot completes 15% of the same kind of layout. One path-planning constant was adjusted once after the pilot first missed its pre-registered 90% line (88%, then 97%). All predictions, the adjustment and the checks: [data generation results](docs/phases/01-data-generation/results.md).

#### World-model training (phase 02)

Fifteen GRU world models were trained on those datasets (D-base, D-challenge, half of each, and a mixed set of both halves; seeds 0–2; 60 epochs after one pre-registered extension from 30) and scored once on both test sets with the shipped model as a reference row. No model reported elsewhere in this file was replaced. LiDAR skill is 1 − RMSE / persistence RMSE. In-domain 10-step skill is 0.20 (base) and 0.25 (challenge); across course types it falls to 0.03 and 0.01, so a model trained on one course type barely beats persistence on the other. The mixed model reaches 0.15 and 0.23. Five of six pre-registered predictions held; the one-step collision prediction failed, with 8 of 18 in-domain rows (all on D-base) no better than the base rate by Brier score. These are open-loop forecast errors, not navigation results. All cells, predictions and limits: [world-model training results](docs/phases/02-world-model-training/results.md).

### Prediction quality

All horizons use the same 256 sampled test windows, with up to 32 steps of real-history warm-up. No prediction crosses a waypoint change. Persistence means holding the current observation constant.

| Horizon | GRU normalized state RMSE | Persistence state RMSE | GRU LiDAR RMSE | Persistence LiDAR RMSE |
|---|---:|---:|---:|---:|
| 1 step / 0.1 s | 0.299 | 0.908 | 0.306 m | 0.367 m |
| 5 steps / 0.5 s | 0.404 | 0.966 | 0.403 m | 0.467 m |
| 10 steps / 1 s | 0.363 | 0.950 | 0.509 m | 0.631 m |
| 20 steps / 2 s | 0.466 | 0.995 | 0.611 m | 0.864 m |

One-step collision estimates over all 20,010 test transitions had **88.4% recall and 40.9% precision** at probability threshold 0.5, with 43 positive events. Class-weighted training does not ensure calibrated probabilities. The sampled long-horizon forecasts contained very few collision events and missed the single positive event at 20 steps, so they do not establish reliable long-range collision prediction.

Evidence: [forecast metrics](runs/forecasts/forecast.json), [forecast comparison](runs/forecasts/forecast.png), [example rollout](runs/forecasts/forecast_example.png).

### Verification and demonstrations

The automated tests cover the Gymnasium interface, reproducible resets, hover/velocity/yaw control, collisions, LiDAR, waypoint target handling, time limits, independent simulator clients, split IDs, sequence boundaries, padding masks, angle wrapping, recurrent planning history, invalid-prediction fallback, and matched forecast populations.

The end-to-end smoke run exercised collection, GRU training, PPO training, checkpoint loading, prediction evaluation and navigation evaluation. Its tiny models intentionally do not establish task performance.

- [GRU + MPC video](runs/demo-mpc/mpc.mp4): three waypoints, no collision, 8.7 seconds of simulated flight. Orange/blue paths are learned forecasts; green is the actual path.
- [PPO video](runs/demo-ppo/ppo.mp4): the same course, three waypoints, no collision.
- [Scripted diagnostic video](runs/demo/guided.mp4): local guidance with no learned model.

The videos were decoded and frames/plots inspected after export. See the [README](README.md) for launch and reproduction commands.

### Limits of the original benchmark

These initial courses are intentionally forgiving: fixed room size and starting location, modest waypoint jitter, and a reserved collision-free tube along the waypoint route. The scripted controller also succeeds on every course. The result demonstrates a functioning learned-prediction control pipeline, **not superiority over PPO or general obstacle-avoidance reliability**.

A separate challenge set with obstacles blocking direct waypoint paths, varied room widths and starts, and narrow passages would test generalization beyond the original benchmark. Longer missions and denser layouts are exposed by CLI flags. The original evaluation used the sparse three-waypoint scenario.
