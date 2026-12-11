# Summary of Yikai's work

## In short

- The GRU world model with MPC fails on the harder "challenge" courses on its own (9 of 100 test courses). With a privileged subgoal from a map planner it reaches 84 of 100. PPO trained in the same budget reached 0 of 100.
- Six phases of transformer world models did not beat the GRU.
- Training a policy inside the frozen GRU is not faster than PPO in the simulator once the cost of the GRU and its data is counted.
- I built a batched GPU copy of our PyBullet simulator and used it to reproduce the SuperMimic training loop (world model refitted online, policy trained by backpropagation through it). The first full runs lose to PPO on success: the policy stops just outside the last goal. A one-flag fix removes this in a short diagnostic. Three full-length runs with the fix are training now, and a pre-registered test on fresh courses will decide whether it holds.

## How the phases connect

Project goal, in my wording: fly a simulated quadcopter through cluttered courses with a learned world model, and find out what the learned model gives us over model-free PPO. Since the TA's feedback the second half is stated more sharply: does a learned model make policy training faster?

Each phase answered one question, and its answer set the next question.

| Phases | Question | Answer | What it led to |
|---|---|---|---|
| 01, 02, 04 | Report 1's courses were too easy to separate controllers. Can the GRU model harder ones? | Yes in-domain; skill does not transfer between course types. | A harder benchmark, and the GRUs, collision warning and lead head used by every later phase. |
| 05 | Does the GRU with MPC fly the harder courses? | Not on its own (9 of 100). With a subgoal from a map planner, 84 of 100. PPO in the same budget, 0. | The model is good enough for short-range control; the weak part is finding the route. |
| 06 to 11 | Would a transformer world model fly better than the GRU? | No, in six attempts. | We keep the GRU. The TA advised the same and asked us to centre the project on training speed. |
| 12 (stopped) | Is training a policy inside the frozen GRU a fast substitute for the simulator? | Not answered: the policy exploited the frozen model and collapsed, and the setup dropped the online refit of the paper it cited. | Two separate follow-ups: measure the frozen-GRU case properly (13), and reproduce the paper's loop exactly (12r). |
| 13 | Measured properly, is training inside the frozen GRU faster than PPO in the simulator? | No, once the 107 minutes for the GRU and its data are counted; the policy still collapses at the end. | A frozen offline model is not enough. The model has to be refitted while the policy trains. |
| 12r, Part 1 | Online refit needs far more simulator data than PyBullet gives. Can we get it? | Yes: a batched GPU copy of our simulator, 14 times faster, agreeing with PyBullet on six gates. | Makes the online loop affordable; also gives PPO a faster simulator, so the comparison is fair. |
| 12r, Part 2 | With the model refitted online (SuperMimic), is training faster than PPO, and as good? | As in the paper: half the simulator transitions to 0.90 goal progress, not faster in wall-clock time, and far fewer successes because the policy parks. With a one-flag fix: 441 of 450 successes on fresh courses against 416 for PPO. | The fix passed its pre-registered follow-up test (F1 to F3). |

Read in order, the phases narrow the project. Phases 01 to 05 built the benchmark and showed where the GRU with MPC works and where it does not. Phases 06 to 11 closed off the "bigger model" direction. Phases 12, 13 and 12r then ask the question the TA set, in two steps: a frozen model is not faster (13), so the remaining test is a model that is refitted during training (12r). The 12r follow-up test passed: with the parking fix the refitted-model method matches PPO on success and needs fewer simulator transitions.

## 1. Harder courses and data (phases 01, 02, 04)

**Question.** Report 1 used easy courses where every controller scored 30 of 30. Can the GRU model harder ones?

I added challenge courses: variable room width, gate walls and blockers (figure 1).

![Challenge course layouts](../docs/phases/01-data-generation/challenge-layouts.png)

*Figure 1. Challenge course layouts.*

- Data: 200,068 base transitions (1,529 episodes) and 200,196 challenge transitions (1,326 episodes). The challenge data is flown by a map-privileged A* follower (96.9 % success).
- 15 GRUs trained (3 seeds, 60 epochs). 10-step LiDAR skill is 0.20 (base) and 0.25 (challenge) in-domain, but 0.03 and 0.01 across domains. A model trained on the mix gets 0.15 and 0.23.
- Phase 04 added more datasets, a calibrated collision warning and a "lead" head that predicts collisions a few steps ahead.

**Answer.** Yes in-domain, but the skill does not transfer between course types.

## 2. Closed-loop fixes on challenge courses (phase 05)

**Question.** Does the GRU with MPC fly the harder courses?

Three arms, all with the same GRU: A = plain MPC; B = MPC with a subgoal from an A* path and the true position (privileged); C = MPC with a veto that blocks actions predicted to collide. PPO with 2.0 M transitions is the model-free baseline. Successes:

| Arm | Validation, 75 courses | Final test, 100 untouched courses |
|---|---|---|
| A, MPC | 12 | 9 |
| B, MPC + subgoal | 67 | 84 |
| C, MPC + veto | 20 | 23 |
| PPO, 2.0 M transitions, 3 seeds | 0 | 0 on every seed |

![Arms B and C beside A on 75 courses](../docs/phases/05-closed-loop-fixes/paired_outcomes.png)

*Figure 2. Arms B and C beside A on the 75 validation courses.*

![PPO on challenge courses](../docs/phases/05-closed-loop-fixes/ppo_learning_curves.png)

*Figure 3. PPO learning curves on challenge courses.*

- A to B and A to C are both significant on validation (p < 1e-15 and p = 0.021). On the test courses A against C is 17 gained, 3 lost (p = 0.0026).
- The veto gain holds on all three seeds (A 12/8/5, C 20/20/20 of 75), but it mostly turns collisions into timeouts: it stops the drone, it does not find the way.
- A 2x2 over three seeds shows the lead head is the consistent step under arm B (means 55.3 without it, 67.7 with it). Data flown by the planner helps only when the lead head is absent. Why the lead head helps was not examined.
- Five of six pre-stated test predictions held; the sixth missed by one course.

**Answer.** Not on its own. The model is good enough for short-range control once something else gives it the route.

## 3. Transformer world model (phases 06 to 11): negative

**Question.** Our stretch goal: would a transformer world model fly better than the GRU?

- Under arm B on 75 courses the mean over seeds was GRU 63.7, small transformer 38.7, large transformer 46.7.
- A validation loss within 4 % of the GRU's did not predict flight results.
- The small transformer fails almost only by collision, and how often depends strongly on the seed: 8 to 101 failed flights of 150 per seed, against 8 to 25 for the GRU.
- Each fix moved the failures instead of removing them (figure 10, right). The rollout fix (r22) helped some seeds and hurt others. Recalibrating the collision risk (pcal) cut collisions from 42.7 to 10.5 of 150 but added 14.8 timeouts. Flattening its slope (arm R) removed most timeouts and brought the collisions back.
- The best single-model variant stayed below the GRU on fresh courses (phase 08, 150 courses: GRU 133.3 successes over 3 seeds, pcal 124.7 over 6 seeds).
- Ensembles of three transformers came closest (phase 11: 18.5 failed flights of 150 with the quorum rule, against 14.3 for a single GRU). The quorum removed the ensemble's timeouts, but collisions rose, so the phase's own pass rule failed.

![Validation loss against flight successes, and failures by type for each fix](figures/p06_11_transformer_gap.png)

*Figure 10. Left: validation loss against arm B successes of 75 for the nine phase 06 models; the losses are nearly equal, the successes run from 19 to 68. Right: mean failed flights of 150 by type, on three different sets of new courses (phases 08, 09 and 11); a small circle is one flight. Numbers on different course sets are not directly comparable.*

**Why it fails: not established.** The results show what the gap is not explained by: validation loss does not predict it, and no offline metric we checked picks the good seeds. Phase 07 tested five candidate causes. Four were not shown (calibration regime, short context, seed luck, input shift from the route subgoal). The fifth, the way the model is rolled out during training, was supported in phase 07, but its fix (r22) did not repeat on three new seeds in phase 08. What the data does show is a model whose closed-loop collision rate varies widely from seed to seed, and fixes that trade collisions for timeouts.

**Answer.** No.

## 4. Is learning inside the frozen GRU faster? (phase 13)

**Question.** The TA's question in its first form: is a policy trained inside the frozen GRU ready sooner than PPO trained in the simulator?

- PPO in PyBullet crosses the target score in 7 to 10 minutes.
- A policy trained by backpropagation through the frozen GRU crosses in 3 minutes on 2 of 3 seeds, but the GRU and its data cost 107 minutes first (figure 4).
- PPO trained inside the GRU never crosses.
- Rollouts in the GRU are 89 times faster than PyBullet (we predicted at least 200).
- On fresh courses PPO in the simulator finishes at 0.90 to 0.96 success. The policy trained in the GRU collapses to 0 at the end; its best saved checkpoint gets 0.65 to 0.69 (figure 5).

![Score against wall-clock, with and without the GRU's cost](../docs/phases/13-frozen-gru-speed/fig1.png)

*Figure 4. Score against wall-clock, with and without the GRU's cost.*

![Fresh-course results by arm](../docs/phases/13-frozen-gru-speed/fig3.png)

*Figure 5. Fresh-course results by arm.*

**Answer.** No. A frozen offline model is not enough, which is why phase 12r refits the model while the policy trains.

## 5. SuperMimic reproduction (phase 12r)

**Question.** With the world model refitted online, is training faster than PPO, and as good?

### 5.1 The method

Paper: Liao et al., "SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model", CoRL 2026, arXiv:2610.28480v3. The loop: fly the policy in a GPU simulator, keep a replay buffer, refit the world model online, update the policy by backpropagation through 32 model steps.

**What differs from the paper.** The training loop, optimiser, network and hyperparameters follow the paper's code. The task parts are ours: drone state, 44-d observation with LiDAR, reward and termination. We use no domain randomisation, three seeds, and 75,000 iterations (23.4 % of the paper's length).

### 5.2 Part 1: the GPU simulator (done)

A batched PyTorch copy of our PyBullet setup. It passes six agreement gates against PyBullet, from single physics steps (position within 1e-9 m in 64-bit) to closed-loop flights (same outcome on at least 48 of 50 courses). Speed: 27,396 transitions per second at 4,096 environments, against 1,969 for PyBullet.

### 5.3 Part 2: the arms

Five in total: four in the first experiment and one added for the follow-up test.

| Arm | What trains the policy | Where it trains | Role |
|---|---|---|---|
| S-mlp | SuperMimic loop with the paper's MLP world model | GPU simulator | The faithful reproduction |
| S-gru | The same loop with a GRU core as the world model | GPU simulator | Does a recurrent model change the result? |
| P-gpu | PPO | GPU simulator | The controlled baseline |
| P-sim | PPO, 2 M transitions (checkpoints from phase 12) | PyBullet | Reference only |
| S-mlp-nosucc | S-mlp without the soft success term in the termination probability | GPU simulator | The fix for parking, judged in the follow-up test |

- S-gru is not our offline GRU from the earlier phases. It predicts the true state and is refitted online, like S-mlp; only the dynamics network differs.
- P-gpu uses the same simulator, reset sampler, course pool and number of simulator transitions as an S run, so S against P-gpu differs only in the learner. P-sim is not a controlled baseline; it shows where the old pipeline stood.
- S-mlp, S-gru and P-gpu were each trained on seeds 0, 1 and 2 (the nine runs below). S-mlp-nosucc has the same three seeds.
- Every arm is scored the same way: flown in PyBullet on courses none of them trained on. In the follow-up test S-mlp-nosucc is judged against P-gpu, with the original S-mlp as the control; S-gru is not flown again.

### 5.4 First full runs: the method loses to PPO on success (done)

Nine runs on A100s, 210 GPU-hours. Successes of 450 on 150 fresh PyBullet courses, flown once:

| Arm | Final checkpoint | Best checkpoint on validation |
|---|---|---|
| S-mlp (as in the paper) | 10 | 244 |
| S-gru (GRU as the model) | 1 | 295 |
| P-gpu (PPO in the GPU simulator, same budget) | 406 | – |
| P-sim (PPO in PyBullet, 2 M transitions) | 415 | – |

![Final test outcomes, 450 flights per row](figures/p12r_final_outcomes.png)

*Figure 6. The final test. Outcomes of 450 PyBullet flights per row: S-mlp and S-gru at the final and at the best checkpoint, P-gpu, P-sim. "Parked" here and in figures 7 and 8 is a timeout at 0.90 goal progress or more. Parked flights are 361 and 396 of 450 at the final checkpoints of S-mlp and S-gru, and 0 for P-gpu.*

On strict success the reproduced method loses clearly to PPO.

### 5.5 Why: the policy parks

The policy stops 0.30 to 0.31 m from the last goal, just outside the 0.30 m radius, and waits for the timeout. I count parked flights as failures. Figure 7 shows that this is not a late collapse: parking dominates from early in training.

![Successes and parked flights per checkpoint](figures/p12r_selection_curves.png)

*Figure 7. Successes and parked flights of 50 validation courses at each saved checkpoint over training, S-mlp and S-gru, three seeds and their mean. Successes appear at single checkpoints and do not hold.*

The supported cause is a soft success term in the termination probability that cuts the return near the goal.

### 5.6 The fix, in a short diagnostic

One flag removes that term. In an 8,000-iteration diagnostic on seed 0 it gave 49 to 50 successes of 50 at every checkpoint, against 9 to 33 for the control.

![Diagnostic: control beside the run without the success term](figures/p12r_diagnostic_nosucc.png)

*Figure 8. The diagnostic. Outcomes of 50 flights at checkpoints 3,000 to 8,000, control beside the run with the success term removed. One seed, GPU simulator, not a test result.*

### 5.7 Training speed in the first runs

 The four pre-stated predictions pass, but they were written on goal progress, not success, so they say how fast the policy gets near the goal, not how fast it succeeds.

- Per simulator transition S-mlp is faster: it reaches 0.90 goal progress in half the transitions of PPO (medians 1.23 M against 2.46 M).
- Per second it is not: 531 s against 443 s.

![Speed to 0.90 goal progress, per transition and per second](figures/p12r_speed_to_goal_progress.png)

*Figure 9. Left: mean goal progress on the 50 validation courses (GPU simulator) against simulator transitions, one line per seed, first 20 M of 307 M transitions. A dot marks where a seed reaches 0.90 and holds it at the next save; a triangle marks the median of the three seeds. Right: wall-clock time at those crossings.*

### 5.8 The full runs with the fix

Three full-length runs (75,000 iterations, seeds 0 to 2) with the success term removed, on rented GPUs. On the 50 validation courses every saved checkpoint from iteration 4,000 on scores 45 to 50 of 50, and the final checkpoints score 50, 49 and 50. The original runs ended at 0 to 3 of 50. The test plan below was not changed after these numbers were seen.

The fixed runs reach 0.90 goal progress after 0.82 M, 1.23 M and 0.82 M simulator transitions (median 0.82 M, against 2.46 M for PPO). Their wall-clock times (285 to 421 s) come from different machines than PPO's and are not compared.

### 5.9 The follow-up test: the fix holds

Written down and pushed before any of these runs was flown. 150 new courses, flown once in PyBullet. The fix counts as holding if:

- (F1) the final checkpoint is within 15 of 150 of the best one on at least 2 of 3 seeds;
- (F2) the finals total at least 360 of 450, no seed under 100;
- (F3) the total is within 45 of PPO's.

Successes of 450 at the final checkpoint, per seed in brackets:

| Arm | Final checkpoint | Best checkpoint on validation |
|---|---|---|
| S-mlp-nosucc (the fix) | 441 (148, 146, 147) | 447 (149, 148, 150) |
| S-mlp (control, original runs) | 9 (0, 0, 9) | 223 (48, 133, 42) |
| P-gpu (PPO in the GPU simulator, same budget) | 416 (140, 135, 141) | – |
| P-sim (PPO in PyBullet, 2 M transitions) | 417 (138, 141, 138) | – |

![Follow-up test outcomes, 450 flights per row](figures/p12r_followup_outcomes.png)

*Figure 11. The follow-up test. Outcomes of 450 PyBullet flights per row. The control parks on 364 of 450 flights at its final checkpoint; the fixed runs park on 3.*

- F1 passes: each seed's final checkpoint is within 3 of its best one.
- F2 passes: 441 of 450, lowest seed 146.
- F3 passes: 25 more successes than P-gpu (paired 95 % interval +11.8 to +38.2).
- The control repeats the collapse (9 of 450), so the new courses are not simply easier.
- All three verdicts also pass on seeds 1 and 2 alone, so they do not rest on seed 0, the seed used in the diagnostic.
- In the GPU simulator the same final checkpoints score 148, 148 and 148, so the result does not depend on which simulator flies them.

Known limits: the fix was found after seeing the first results, the fixed runs used different machines from the originals, and three seeds is a small sample.

**Answer.** With one flag changed from the paper's setup, yes on quality and on simulator data: 441 of 450 successes against 416 for PPO, and a third of the transitions to get near the goal. Without that flag the method parks and loses. Wall-clock time was not faster in the first runs and was not measured on the same machines for the fixed runs.
