# Phase 06 — transformer world model: spec (rev 2, 2026-11-30)

Rev 2 folds in the adversarial review: arm B decision rule restated in failures (the rev 1 rule was
unreachable at the 75-course ceiling); cache, slide and trim semantics defined with a reference
function and tests; no-mutation rule; latency gate now times `observe_transition` too; full flight
command with `--scenario challenge`; determinism span named; range test, data-equality check and
implementation details added.

Branch `yikai-transformer-world-model`, cut from local main `89b6cb6`. Nothing is pushed in this phase
without asking; `origin` is never touched.

## 1. Question

Does replacing the GRU in the world model with a causal transformer change closed-loop flying on
challenge courses, when everything else (data, heads, loss, calibration, planner) is held fixed?

The registered expectation is **no improvement**: phase 05 showed that the planner fails without a
route (arm A 12/8/5 of 75 across the final model's seeds) and flies well with one (arm B 67/69/69),
so the limit is the missing route, not the sequence model. A null result is an acceptable outcome of
this phase; the phase exists to test that reasoning, not to ship a better model.

## 2. Scope

### 2.1 Fixed set-up (every model, every flight)

| Item | Value | Source |
|---|---|---|
| Training data | `data/flights-local data/flights-challenge data/mpc-train-sparse data/mpc-train-challenge`, caps `150000 150000 0 0` | `docs/phases/04-data-and-world-model/plan-stage-w.md` T10 (`mixed+mpc`) |
| Validation data | `data/val-sparse-v2 data/val-challenge-v2 data/val-mpc-sparse data/val-mpc-challenge` | same |
| Training flags | `--patience 8 --epochs 100 --rollout-steps 5 --lead-steps 5`, sequence length 32, batch 64 | same; defaults in `dreamnav/cli.py` |
| Optimiser | Adam 3e-4, grad-norm clip 1.0 (hard-coded) | `dreamnav/train.py` `train_world` |
| Loss | unchanged `batch_loss` | `dreamnav/train.py` |
| Heads | delta (44), collision (1), lead (1, 5 steps) with the GRU model's initialisation | `dreamnav/model.py` `GRUWorldModel.__init__` |
| Calibration | `dreamnav calibrate --world world.pt --data <the four val sets> --output world-cal.pt` | `dreamnav/calibrate.py` |
| Planner | horizon 10, 128 candidates, 16 elites, 4 iterations (defaults of `MPCConfig`) | `dreamnav/config.py` |
| Flight extras | `--stop-table runs/phase05/stopping-table.json --step-log` | `_scripts/p05/x_fly.sh` (`final`) |
| Training seeds | 0, 1, 2 for every model | GRU seed spread is up to 14 courses |
| Device | CPU, one thread per run, WSL Ubuntu | as the GRU matrix |

### 2.2 Models

| Name | Architecture | Parameters (target) |
|---|---|---|
| `gru` (reference) | existing `runs/world-v2-matrix/mixed+mpc-lead5/seed{0,1,2}/world-cal.pt`; **not retrained** | 95,982 |
| `tf-small` | `d_model` 64, 2 layers, 4 heads, feed-forward 128, context 32 | 90,542 |
| `tf-large` | `d_model` 128, 3 layers, 4 heads, feed-forward 256, context 32 | 430,574 (4.49× the GRU) |

Counts are with the lead head, excluding the `mean`/`std` buffers, and are pinned exactly by a test.
Each transformer's `training.json` must match the GRU's at the same seed on `train_transitions`,
`validation_transitions`, `positive_weight`, `lead_positive_weight` and `data_sources`; a script
asserts this before calibration.

Both transformers are trained once per seed with the recipe above and **no hyperparameter tuning**
(no warm-up, no learning-rate search, dropout 0). This is a disclosed narrowing: a null result reads
"a transformer trained with the GRU's recipe", not "transformers in general".

### 2.3 Transformer design

New class `TransformerWorldModel` in `dreamnav/model.py`, same public surface as `GRUWorldModel`:

- Constructor `__init__(self, mean=None, std=None, lead_steps=None, d_model=64, layers=2, heads=4,
  feedforward=128, context=32)`.
- Token for step t: the existing encoder (`Linear(44,128) SiLU Linear(128,64) SiLU`) applied to the
  normalised observation, concatenated with the 4 actions, projected by `Linear(68, d_model)`, plus a
  learned position embedding indexed from 0 **within the current window**.
- Body: `layers` pre-norm blocks (LayerNorm → causal multi-head self-attention → residual;
  LayerNorm → `Linear(d_model, feedforward)` SiLU `Linear(feedforward, d_model)` → residual), final
  LayerNorm, dropout 0. Attention is hand-written (query/key/value/output `Linear` layers with bias),
  not `nn.TransformerEncoderLayer`, because the cache needs access to keys and values.
- Heads take `d_model` inputs; their initialisation is identical to the GRU model (delta std .001 /
  zero bias; collision and lead bias −3). Prediction is `obs + delta * std` with the same Euler wrap.
- `forward(observations, actions, hidden=None, return_lead=False)` and
  `step(observation, action, hidden=None, return_lead=False)` return the same tuples as the GRU model.
- **Reference function** `reference_window_output(model, tokens)` (in the tests): a from-scratch
  causal pass over an explicit token window `[B, L, d_model]`, positions 0…L−1, no cache, returning
  the last position's features. Every rule below is tested against it.
- **Semantics (one rule):** the output at step t equals the reference function on the window held at
  t. The window is the tokens since the last reset, limited as follows:
  - `step` on a window of fewer than `context` tokens appends the token and computes only the new
    position against cached keys and values.
  - `step` on a full window drops the oldest token, appends, and **recomputes the whole window from
    position 0** (the cache is rebuilt, never reused across a slide).
  - `forward` with `hidden=None` and `T <= context` is a single causal pass (the training path) and
    returns the hidden a step loop would have produced. Any other `forward` call is the step loop.
- **Hidden state** is an opaque immutable-by-convention object holding the token window and per-layer
  caches. No caller may index it. `step` and `expand_hidden` **never mutate their input**; they
  return a new object (the planner hands the same `self.hiddens[i]` to several rollouts per `act`).
- **Differentiable:** `step` and the caches carry gradients (the training rollout loss in
  `batch_loss` passes the hidden from `forward` into `step` under grad). No `detach`, no
  `inference_mode`, no `no_grad` inside the model.
- **New method on both models:** `expand_hidden(hidden, n, steps)` returns the state for `n` parallel
  rollouts of `steps` further steps.
  - GRU: exactly today's expression `hidden.expand(-1, n, -1).contiguous()`; `steps` ignored.
  - Both: `hidden=None` returns None.
  - Transformer: raises `ValueError` if `steps >= context`. Keeps the last `context - steps` tokens
    (all of them if there are fewer); if any token was dropped, **recomputes the trimmed window from
    position 0 at batch 1**; then expands tokens and caches to `n`. The `steps` appended tokens then
    never slide the window. At rollout step j the context is at most `context - steps` real tokens
    plus j imagined ones (22 + j with the flight settings).

Why the cache matters: without it every one of the 40 rollout steps per plan recomputes 128 × 32
tokens, which is not expected to fit the 100 ms deadline on one CPU thread.

### 2.4 Code changes outside the model class

1. `dreamnav/planner.py` `CEMPlanner._member_rollout`: the hidden expansion line becomes
   `hidden = model.expand_hidden(hidden, n, horizon)`, using that method's existing `horizon`
   argument. This is the only place outside tests that assumes a tensor hidden. No other planner
   change. `tests/reference_planner.py` is **not** changed; the existing bit-identity test in
   `tests/test_ensemble.py` is the guard that the GRU path is unchanged.
2. `dreamnav/model.py` `load_world_model`: dispatch on `checkpoint.get("architecture", "gru")`;
   `"transformer"` builds `TransformerWorldModel(**checkpoint["model_config"], lead_steps=...)`; any
   other value raises `ValueError`. Checkpoints without the key (many tests) still load as GRU.
3. `dreamnav/train.py` `train_world` and `dreamnav/cli.py` `train-world`: new flags
   `--architecture {gru,transformer}` (default `gru`), `--d-model`, `--layers`, `--heads`,
   `--feedforward`, `--context`. The checkpoint's `"architecture"` (today hard-coded `"gru"` in
   `train_world`) comes from the flag and, for the transformer, `"model_config"` is stored.
   `training.json` gains `architecture`, `model_config` and `parameters`. With the default, training
   behaviour and checkpoint contents are unchanged. `--sequence-length` greater than `--context` is
   rejected for the transformer. Plot and report titles that say "GRU" are left as they are.
4. `dreamnav/calibrate.py`, `dreamnav/evaluate.py` (`evaluate_world`), `scripts/lead_time.py`: no
   change intended; they treat hidden as opaque. A test per consumer confirms it runs with a
   transformer checkpoint.

### 2.5 Evaluation courses

New, never-used challenge validation span **1360000–1360074**, flown with
`evaluate --scenario challenge --split val --layout-offset 360000 --episodes 75 --seed 0` (the CLI
default scenario is `sparse`, so `--scenario challenge` is mandatory). The review confirmed the span
appears nowhere else and that all 75 ids generate with a route. It is registered before any flight in
`data/planned-ranges.json` (row `first 1360000, last 1360074, scenarios ["challenge"]`) and
`docs/phases/04-data-and-world-model/seed-ranges.md` (CRLF file), with a `tests/test_phase06_ranges.py`
modelled on `tests/test_phase05_ranges.py`, a clean `scripts/check_ranges.py data --retired
data/flights`, and the phase 05 line-ending check. The reused span 1350000–1350074 and the spent test
span 2450000–2450099 are not flown.

Flights, one at a time, all on that span:

| Model | Arm A `mpc` | Arm B `mpc+subgoal` |
|---|---|---|
| `gru` seeds 0/1/2 | 3 flights | 3 flights |
| `tf-small` seeds 0/1/2 | 3 flights | 3 flights |
| `tf-large` seeds 0/1/2 | 3 flights | 3 flights |

18 flights if both transformers pass the latency gate (2.6). The GRU flights are the shared baseline
on the same fixed course set. Outputs go to `runs/phase06/<model>-seed<s>-<arm>/`, driven by a new
`_scripts/p06/fly.sh` (outside the repo) that refuses to run if the output exists, if `dreamnav` or
`scripts` are dirty, or if the predictions commit is not an ancestor of HEAD, and that after each
flight asserts `summary.json` has `env_config.scenario == "challenge"` and
`layout_seed_start == 1360000`.

### 2.6 Latency gate (before any transformer flight)

`evaluate.py` `run_episode` times only `set_context` + `act`; the history update
(`observe_transition`) is untimed and deadline misses are only logged, never penalised. For the
transformer the history update is real work, so the gate times both.

A benchmark script, CPU, `torch.set_num_threads(1)`, WSL: feed 40 warm-up transitions through
`observe_transition`, then 300 control steps, each timing `act` + `observe_transition` together. Run
on the **trained, calibrated seed 0 checkpoint** of the GRU and of each transformer.

- Pass: p95 of the 300 steps below 100 ms.
- `tf-large` fails: it does not fly; recorded as "failed the latency gate" with the measured numbers,
  and its flights are marked "not flown" (not scored). It is not shrunk to fit.
- `tf-small` fails: stop and ask the user.
- Sanity: the GRU mean must fall in 10–30 ms (flights recorded 18.1 ms for `act` alone); otherwise
  the benchmark is wrong.

Flights also record `latency_mean_ms`, `latency_p95_ms` and `deadline_miss_fraction` as usual.

### 2.7 Tasks in order (riskiest first)

1. Register the course span; commit predictions (`predictions.md` part 15) — before any training.
2. `TransformerWorldModel` with step/forward equivalence, cache equivalence and parameter-count tests.
3. `expand_hidden` on both models and the planner line; GRU bit-identity guard.
4. Loader dispatch and training/CLI flags; consumer tests (calibrate, evaluate_world, lead_time).
5. Latency benchmark script (tried on untrained models as an early warning only).
6. Train 6 models (3 seeds × 2 sizes), check data equality, calibrate each.
7. Binding latency gate on the trained seed 0 checkpoints; GRU flights (6); transformer flights
   (up to 12).
8. Score with `scripts/nav_compare.py`, write `results.md`, mark predictions.

Droppable, in this order if time runs out: `tf-large` arm A flights, then all of `tf-large`.

### 2.8 Set-aside ledger (not in this phase)

- Any tuning of the transformer (learning rate, warm-up, dropout, context length, size beyond the two).
- Arm C (veto), the 2×2 data/lead-head matrix, sparse courses, ensembles, the lead head inside the planner.
- Longer horizons or more candidates.
- The stuck-hover latch (`dreamnav/planner.py` `act`, no valid candidate), `lead10` models.
- A fresh-course replication of the phase 05 headline as its own result (the GRU flights here happen
  to provide one for A and B; it is reported as the baseline, not as a new claim).
- Any new figure: the report is at 5 of 5; results are tables unless the user says otherwise.

## 3. Pre-registered predictions (`predictions.md` part 15, committed before training)

Counts are of 75 on courses 1360000–1360074. Arm A is counted in successes; arm B, which sits near
the ceiling (phase 05: 67/69/69), is counted in **failures** so that an improvement is reachable.

- **R1 (GRU baseline, arm A):** each seed 3–15 successes.
- **R2 (GRU baseline, arm B):** each seed 3–17 failures.
- **R3 (transformers, arm A):** each seed of each size 2–16 successes, and the improvement rule below
  is not met.
- **R4 (transformers, arm B):** each size's three-seed mean is at most 30 failures, and the
  improvement rule below is not met. (More failures than the GRU is allowed and would not surprise:
  an untuned transformer with a 32-step window may fly worse.)
- **R5 (route still decides):** for every transformer seed, arm B has at least 35 more successes than
  arm A.
- **R6 (latency):** `tf-small` passes the gate; `tf-large` has a higher mean than `tf-small`. No
  prediction on whether `tf-large` passes.
- **R7 (open loop):** neither transformer's `best_val_loss` in `training.json` is more than 10 % below
  the GRU's at the same seed.

**Decision rules**, fixed now. The paired test is `success.mcnemar_p` from `scripts/nav_compare.py`
(two-sided, exact) on seed-matched flights (seed s against seed s), significant at 0.05 **in the
stated direction**.

- **Improvement, arm A:** the transformer's three-seed mean is at least 6 successes above the GRU's
  **and** at least two of three paired tests are significant in the transformer's favour.
- **Improvement, arm B:** the transformer's three-seed mean failures are at most half the GRU's
  **and** at least two of three paired tests are significant in the transformer's favour.
- **Worse, either arm:** the transformer's three-seed mean is at least 8 successes below the GRU's
  **and** at least two of three paired tests are significant in the GRU's favour.
- Anything else is reported as "no difference shown". A size that did not fly is "not scored".

## 4. Acceptance and gates

- Full test suite green (baseline 471 passed) after the last code change; no existing test edited
  except to add cases.
- GRU path unchanged: `tests/test_ensemble.py` bit-identity test passes untouched, and a five-course
  arm B flight with the final GRU checkpoint on the val smoke ids 1950000–1950004 (reserved for
  smokes in `seed-ranges.md`) gives identical `episodes.csv` and `steps.csv` at main `89b6cb6`
  (flown before the first code commit) and at the branch head, latency columns excluded.
- Transformer tests, all against the reference function, to 1e-5:
  - single-pass `forward` equals the step loop for `T = context`;
  - the step loop for `T = context + 8` (slides) equals the reference on each explicit window;
  - a `steps`-long rollout after `expand_hidden` at history lengths 0 (None), 5, 22 and 40 equals the
    reference on the explicit trimmed-plus-imagined windows, and equals `n` independent rollouts;
  - `expand_hidden` with `steps >= context` raises `ValueError`;
  - no mutation: two successive `CEMPlanner._rollout` calls from the same state give identical
    results, and `observe_transition` afterwards matches a fresh replay of the history;
  - the gradient of the training rollout loss with respect to the encoder weights is non-zero and
    equals the gradient computed through the reference function.
- `python tools/port-guard.py` is not affected (no ports).
- `python tools/port-guard.py` is not affected (no ports).

## 5. Live-smoke checklist (real WSL runs, never mocked)

1. Span 1360000–1360074 generates as challenge layouts with a route for all 75 ids (no flight;
   the review already saw this once, the smoke records it).
2. GRU five-course determinism check, before and after (section 4).
3. One-epoch `train-world --architecture transformer` on the real data for each size: finishes,
   writes a loadable checkpoint, reports epoch time; projected full-run time is recorded. If
   `tf-large` projects beyond 12 hours per run, stop and ask.
4. `calibrate` on a transformer checkpoint writes `world-cal.pt` with the calibration keys.
5. Latency gate run (2.6).
6. One five-course arm B flight with a trained `tf-small` on val smoke ids 1950000–1950004
   (finishes, no deadline misses reported as errors, outputs complete).
7. The 18 (or 12) flights; every `summary.json` present; course ids identical across flights.

## 6. Risks and open points

- **Context differs by design.** The GRU carries unbounded history within a goal segment (up to 600
  steps); the transformer sees at most 32 steps, and 22 real steps at the start of a rollout. This is
  part of what "transformer" means here and is stated in the results.
- **Imagined inputs sit at different positions in training and planning.** The training rollout loss
  feeds the model its own predictions at window positions 5–9 (burn-in 5, then 5 steps); the planner
  feeds them at positions up to 22–31. The loss is kept as it is so the recipe stays the GRU's; this
  may cost the transformer and is stated with any "worse" result.
- **Open-loop numbers use a different rollout.** `evaluate_world` and `scripts/lead_time.py` roll out
  with a sliding full window, the planner with a trimmed one. Open-loop results (R7 uses training
  validation loss only) describe the model, not the exact computation that flies.
- **Training cost of `tf-large` on one CPU thread is unknown** until smoke 3.
- **Calibration and `evaluate_world` use the slow step loop** for the transformer; acceptable if the
  four validation sets calibrate in under an hour, otherwise raise it.
- **Unpaired seeds.** Seed s of the transformer and seed s of the GRU share nothing but the number;
  the paired test is over courses, and the three-seed mean carries the comparison.
- **Six GRU flights are new baseline flights**, about a third of the flight time, required by the
  shared-baseline rule.

## 7. Amendments after approval

Recorded 2026-11-30 while writing and reviewing the plan (`plan.md` rev 2):

- **A1.** `expand_hidden` raises `ValueError` for `steps >= context` even when `hidden` is None (the
  check comes first).
- **A2.** The latency benchmark feeds a fixed synthetic observation stream. Reviewed: `act` does not
  short-circuit on it, there are zero fallbacks, and the window is full after warm-up.
- **A3.** The gradient-equality test uses a tolerance of 1e-4; output equivalences stay at 1e-5.
- **A4.** Tests are written and committed red by Claude; Qwen writes only code.
- **A5.** The benchmark is run on untrained models in T5, before any training. It is an early
  stop-and-ask point: if `tf-large` has p95 of 100 ms or more there, the user decides whether it is
  trained at all.
- **A6.** R7 is reported with `best_val_base_loss` alongside `best_val_loss`.
