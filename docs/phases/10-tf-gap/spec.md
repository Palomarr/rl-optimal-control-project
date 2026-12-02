# Phase 10 — close the transformer–GRU gap: spec (rev 1, 2026-12-02)

**Not yet approved.** Branch `yikai-tf-gap` from local main 4cda808. Never push.

## 1. Question

Over phases 06–09 the GRU arm B world model beats every transformer arm, but the transformer's deficit is
not uniform: some `tf-small` training seeds fly as well as the GRU and others fail by collision, and the
same seeds are good or bad on every course span. Can the transformer's arm B success be brought level with
the GRU's by attacking that seed lottery — (E) averaging the planner over several transformer seeds, or
(S) choosing seeds by a cheap closed-loop screen — without retraining recipe changes?

## 2. Evidence (opened this session)

**The gap is a per-seed property, stable across spans.** `tf-small` arm B successes of 150, same seed,
two fresh spans (phase 08 `results.md` §3, span 1380000–1380149; phase 09 `results.md` §3, span
1390000–1390149):

| seed | 0 | 1 | 2 | 3 | 4 | 5 | mean |
|---|---|---|---|---|---|---|---|
| p08 | 77 | 49 | 115 | 136 | 142 | 123 | 107.0 |
| p09 | 85 | 49 | 114 | 139 | 136 | 110 | 105.5 |
| `gru-B` s0–2 p08 / p09 | 125 / 125 | 133 / 138 | 142 / 141 | | | | 133.3 / 134.7 |

Seeds 1 < 0 < 2 < {3, 4, 5} in both spans; on 75-course spans seed 1 was 25 (phase 06) and 29 (phase 07)
and seed 0 36 and 39. Seeds 3–5 average 133.7 (p08) and 128.3 (p09), within a few courses of the GRU.
The bad seeds fail by collision (p09: seed 1 49/101/0, seed 0 85/65/0). GRU seed spread is 125–142.

**No offline number picks the bad seeds.** Opened `runs/phase0{6,8}/world/tf-small/seed*/training.json`
and `calibrate.log`: `best_val_loss` 0.3759 / 0.3797 / 0.3725 / 0.3788 / 0.3844 / 0.3832 for seeds 0–5 —
seed 4, the best flier, has the worst loss; per-source val loss at the best epoch (`val-mpc-challenge`
0.872–0.888) and the Platt pair (a 0.71–0.86, b −2.33 to −2.96) do not order the seeds either. Phase 07
stage O (`07-transformer-diagnosis/results.md` §3, O5): no offline measure reached Spearman ρ ≤ −0.6 against
flight; those measures are on flown paths, not on the planner's rejected candidates (§8 there).

**The causes phase 07/08/09 tested did not close it.** r22 (matched rollout regime) is seed-dependent over
6 seeds (p08 §4: 2 for, 2 against); pcal and pcalr trade collisions against timeouts along one curve (p09
§1, §5); short context does not hurt the GRU (p07 Q4); `tf-large` shows the same seed spread (p06 §5:
19 / 57 / 64 of 75). Open-loop k = 1 MSE is *better* than the GRU's for every transformer (p07 O1).

**Reading.** Model quality on flown data is the same; flight quality differs by seed and failures are
collisions. That is the signature of a planner (CEM, `dreamnav/planner.py` `CEMPlanner.act`, top-k elites
of `scores`) exploiting seed-specific optimistic errors on candidate actions the data never covered. The
standard remedy is to score candidates under several independently trained models. This is a hypothesis,
tested below.

**The ensemble path already exists and has never been flown.** `dreamnav/planner.py` `CEMPlanner.__init__`
takes a list of models with one (a, b) pair each; `_rollout` runs `_member_rollout` per member (own hidden
state, own predictions), averages `score` over members (`torch.stack(scores).mean(0)`), requires validity
under every member, and feeds the member-mean risk to the hover rule; `disagreement_weight` defaults to 0.
`dreamnav/evaluate.py` (controller set-up, `members > 1` branch) requires `--ensemble-config`, written by
`calibrate --ensemble` (`dreamnav/calibrate.py` `ensemble_threshold`, quantile rule). Phase 04 built and
smoke-flew it on GRU seeds (`04-data-and-world-model/results.md`, Smoke 6: 3-member p95 62.7–63.4 ms);
phase 05 replaced the ensemble runs with fix arms (`05-closed-loop-fixes/spec.md` set-aside row E1), and
phases 06/07 set ensembles aside. `tests/test_ensemble.py` covers GRU members only; no test drives a
multi-member `TransformerWorldModel` (`RolloutHidden` per member) through `_rollout`.

**Latency.** Single `tf-small` p95 32.8 ms, GRU 21.2 ms (p06 §4, one thread). A 3-member `tf-small`
ensemble is ≈ 3 × 30 ms; `scripts/bench_planner.py` `main` benches one `--world` at a time
(`CEMPlanner(model, …, calibration=[(a, b)])`), so it cannot measure an ensemble today. Deadline misses are
logged and never change an outcome (p06 spec 2.6).

**Training recipe** (`dreamnav/train.py` `train_world`): Adam lr 3e-4 constant, batch 64, length 32,
grad-clip 1.0, rollout 5 (burn 5), `pos_weight` ≤ 20, early stop on `val_loss` (patience 8); `tf-small`
seeds 3–5 via `08-replication-seeds-pcal/artifacts/train_tf.sh` (`--train-transitions 150000 150000 0 0
--val-data $VAL4 --patience 8 --epochs 100 --rollout-steps 5 --lead-steps 5 --architecture transformer
--d-model 64 --layers 2 --heads 4 --feedforward 128 --context 32`), 571–729 s per seed in parallel.

## 3. Scope

### 3.1 Fixed set-up
Controller `mpc+subgoal`, `--split val --scenario challenge --seed 0 --stop-table
runs/phase05/stopping-table.json --step-log`, horizon 10, `disagreement_weight` 0, teacher-forced Platt
(`world-cal.pt`) per member. GRU = `runs/world-v2-matrix/mixed+mpc-lead5/seed{0,1,2}/world-cal.pt`.
`tf-small` seeds 0–2 `runs/phase06/world/tf-small/`, 3–5 `runs/phase08/world/tf-small/`.

### 3.2 New training: `tf-small` seeds 6–11
`train_tf.sh` recipe unchanged (same data, flags, patience), seeds 6–11, then `calibrate` (teacher regime,
same four val directories). Six in parallel, ≈ 15 min. These seeds have no flight history; they feed both
arms so neither is selected on outcomes already seen.

### 3.3 Arm E — 3-member `tf-small` ensembles (primary)
Members fixed now, never re-chosen: **E-a = {0, 1, 2}** (two known-bad seeds — the hard test),
**E-b = {3, 4, 5}** (known-good), **E-c = {6, 7, 8}** (fresh, unscreened). Each gets its
`ensemble.json` from `calibrate --ensemble` on its members' `world-cal.pt` and the same four val
directories. No change to `CEMPlanner` scoring.
- **Gate E0 (latency, before any E flight):** `bench_planner.py` extended to bench one ensemble
  (`--ensemble-config`), E-a, 300 steps, one thread. p95 ≤ 100 ms → deployable; > 100 ms → arm E still
  flies (outcomes are unaffected) but every E result is labelled "not deployable at 10 Hz" (open question
  Q1 in §10).
- **Gate E1 (screen, spent span 1370000–1370074, 75 courses):** fly E-a once. Arm E proceeds to fresh
  flights iff E-a successes ≥ 52 (its members' phase 07 mean 44.3 on this span + 8, half the 16-of-150
  margin scaled to 75). Otherwise arm E is dropped and recorded.

### 3.4 Arm S — closed-loop seed screen (secondary)
Each of seeds 6–11 flies the spent span 1370000–1370074 once (single model). **S-sel** = the three with
most screen successes (ties: fewer collisions, then lower seed); **S-rest** = the other three. All six
fly the fresh span, so the screen's predictive value is measured, not assumed.
- **Gate S0 (descriptive gate):** if the screen's success span over seeds 6–11 is < 10, the selection is
  declared uninformative and T5 is "not testable" (arm S still reported).

### 3.5 Control G-E (descriptive)
GRU 3-member ensemble {0, 1, 2} with its own `calibrate --ensemble`, so "ensembling helps the transformer"
can be told apart from "ensembling helps any model".

### 3.6 Fresh span and flights (1400000–1400149, `--layout-offset 400000`)
Register in `data/planned-ranges.json` and the seed-range docs before any training. Shared baseline on this
one span: `gru-B` s0–2 (3), `tf-small` s0–5 (6), `tf-small` s6–11 (6), E-a / E-b / E-c (3, if E1 passes),
G-E (1). ≤ 19 flights, four at a time.

### 3.7 Disclosed narrowings
- An ensemble costs 3× model compute; arm E is a fixed-compute win only if G-E does not gain as much.
- Three ensembles = three samples of arm E; E-a and E-b members were chosen knowing their history (that
  is why both are flown); only E-c is blind.
- The screen uses spent courses already flown by `tf-small` s0–2 and the GRU (p07), pcal (p08 stage M,
  p09 W0); it is a selection set, not evidence.
- Arm S selects 3 of 6; the GRU is not selected. "Gap closed by selection" is a deployment claim, not a
  claim that the architecture matches.
- Ensemble threshold by the existing quantile rule; Platt is per member, teacher regime (not pcal).

### 3.8 Set-aside ledger
Optimizer recipe changes (AdamW, warmup, cosine, weight decay, dropout) — no evidence picks them and no
offline gate exists; disagreement penalty (`disagreement_weight` ≠ 0); pessimistic (max-risk) aggregation;
ensemble sizes other than 3; pcal/pcalr members; r22 members; `tf-large`; context/horizon changes; a
replay audit of each seed's risk on its own collision-preceding steps (needs re-simulation; steps.csv has
no observations); arm A; reserved test courses.

## 4. Pre-registered predictions (`predictions.md` Part 19, committed before seeds 6–11 train or any flight)

Rule v2 / v1 and the cross-lineage rule as in phase 08 §4 (`scripts/phase08_rules.py`). New label for
an arm with k flights against `gru-B` s0–2 (3k pairings, exact McNemar on success):
**gap closed** iff (arm mean failures − `gru-B` mean failures) ≤ 8 **and** at most k of the 3k pairings
are significant against the arm (one third).

- **T0 (testability):** `tf-small` s0–5 vs `gru-B` mean failure gap ≥ 16 on 1400000–1400149. If not, T2
  and T5 are "not testable" (there is no gap to close on this span).
- **T1 (E-a rescues bad seeds, confirmatory):** E-a successes ≥ mean(`tf-small` s0, s1, s2) + 16, and
  E-a is significant *for* against `tf-small` s0 and s1 separately.
- **T2 (arm E closes the gap, confirmatory):** {E-a, E-b, E-c} is "gap closed".
- **T3 (spread, confirmatory):** max − min successes over E-a, E-b, E-c ≤ ½ × (max − min) over
  `tf-small` s0–5 on this span.
- **T4 (screen predicts, confirmatory):** Spearman ρ(screen successes, fresh successes) over seeds 6–11
  ≥ 0.6.
- **T5 (arm S closes the gap, confirmatory):** S-sel is "gap closed", and S-sel mean successes ≥ S-rest
  mean + 16.
- **T6 (descriptive, no direction):** G-E vs `gru-B` singles (cross-lineage rule); arm E vs G-E gap;
  `tf-small` s6–11 vs s0–5 success distribution.

"Ensembling closes the gap" iff T0 ∧ T1 ∧ T2. "Screening closes the gap" iff T0 ∧ T4 ∧ T5. E0, E1, S0 are
gates, not predictions.

## 5. Acceptance and gates
Full pytest green (count at 4cda808 recorded in T0) + new tests, including a multi-member
`TransformerWorldModel` test through `CEMPlanner._rollout` (scores equal the mean of single-member runs
with the same candidates; a one-member transformer list is bit-identical to the plain model).
`git diff 4cda808 -- dreamnav/` empty unless that test exposes a defect (then confined to `planner.py` /
`model.py`, recorded). `scripts/bench_planner.py` ensemble mode: a one-member call reproduces the current
single-world numbers' code path. Golden flights (GRU, `tf-small` s0, five courses 1950000–1950004)
byte-identical. Port-guard clean. Scorer `--selftest` with a known-good and a known-bad fixture per T.

## 6. Compute
Training 6 × ≈ 10–12 min in parallel (≈ 15 min); calibrate 6 × 17 s + 4 ensemble thresholds. Screen: 7
flights on 75 courses (6 singles ≈ 7 min each, E-a ≈ 20 min). Fresh: 15 singles ≈ 13 min each and 4
ensembles ≈ 40 min each, four at a time ≈ 2.5 h. All in WSL as phases 08/09.

## 7. Live-smoke checklist (real WSL)
1. `calibrate --ensemble` on E-a writes `ensemble.json` with 3 members and a threshold in (0, 1).
2. `bench_planner.py` ensemble mode on E-a reports p95; one-member mode matches the stored single row
   within run-to-run noise.
3. `SMOKE=1` E-a flight (1950000–1950004): completes; `summary.json` `mpc_planner.members` lists the three
   checkpoints and the ensemble threshold.
4. `SMOKE=1` flight of one new seed (6) completes; `check_flight.py` passes.
5. Goldens: GRU and `tf-small` s0 five-course flights byte-identical to the phase 09 head.
6. Scorer refuses without the Part 19 commit (exit 6, nothing written).

## 8. Risks
- If transformer failures are a shared bias (all seeds wrong the same way), averaging does nothing; T1
  catches it at E-a.
- Averaging scores can blur a confident member's collision call (mean risk 1/3 of one member's); collisions
  may persist in E-a. Pessimistic aggregation is set aside, recorded as the follow-up.
- Ensemble latency may fail E0; outcomes are still valid, deployability is not (Q1).
- New seeds 6–11 may all be good (no screen signal; S0) or all bad.
- The GRU may also gain from ensembling (G-E), which would shrink what arm E closes at equal compute.

## 9. Review fold
(rev 2 placeholder — adversarial review pending.)

## 10. Open questions for the user
- Q1: if E0 fails (p95 > 100 ms), fly arm E anyway as a non-deployable upper bound (default above), or drop
  it?
- Q2: keep arm S (6 new seeds + 7 screen flights), or run arm E only?
