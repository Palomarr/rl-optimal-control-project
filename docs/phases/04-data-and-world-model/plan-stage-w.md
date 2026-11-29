# Phase 04, stage W — World model (plan, rev 3)

Implements `spec.md` rev 3 §4.2 (W1–W5, W5-L, criterion V-L) on branch `wm/phase-04` (off `main` @ `935a6d2`).
Stage D is merged (`plan.md`, closed); stage E gets its own plan after gate 2. The Status column is the
phase state; update it as tasks close (never re-derive from `git log`).

| Task | What | Executor | Status |
|---|---|---|---|
| T0 | Reference planner copy, replay files to the golden directory, baseline count | Claude | done 2026-11-27 |
| T1 | Platt calibration: helpers, `dreamnav calibrate`, ensemble threshold (W1, W4 threshold) | Qwen, Claude-written tests | done 2026-11-27 |
| T2 | Ensemble planner, threshold precedence, fallback reasons (W4) | Qwen, Claude-written tests | done 2026-11-27 |
| T3 | `--patience`, lead-time head and `--lead-steps` (early stopping, W5-L) | Qwen, Claude-written tests | done 2026-11-27 |
| T4 | `eval-world`: ECE, reliability, calibrated metrics, several `--data`, `--max-windows 0` (W1, W3) | Qwen, Claude-written tests | done 2026-11-27 |
| T5 | `scripts/lead_time.py` (V-L tool) | Qwen, Claude-written tests | done 2026-11-27 |
| T6 | `scripts/braking.py` (required lead) | Qwen, Claude-written tests | done 2026-11-27 |
| T7 | `scripts/world_v2_table.py` (W5 table and shortlist) | Qwen, Claude-written tests | done 2026-11-27 |
| T8 | `predictions.md`, braking, baseline calibration and V-L baseline | Claude | done 2026-11-27 |
| T9 | W2: rollout 5 vs 10 | Claude | open |
| T10 | Timing run, then the W5 and W5-L training runs | Claude | open |
| T11 | Calibrate all, tables, shortlist, V-L verdicts, **review gate 2** | Claude | done 2026-11-28 (`36cda6c`); gate 2 decided by the user (amendments 4–5) |
| T12 | Gates, smokes 5–6, README, `results.md`, merge, handoff | Claude | done 2026-11-28: 393 passed, smoke, G2, G3, G5, G6 green; smoke 6 recorded; merged to local main |

Order. T1 before T2 because the planner consumes the calibration helper. T2 is the riskiest task (it
rewrites the planner every logged flight came from) and carries its own live check. T3's lead head is
needed by T5. T8 writes the predictions before any calibration run and the V-L baseline before any training.
Nothing here is droppable except W2 (T9, optional in the spec; kept because six runs are cheap on 24 cores;
approved as **the first thing to cut if time runs short**, before any W5 or W5-L run).
The plan was approved by the user on 2026-11-27 with the changes listed under "Approval fold-in".

## Review fold-in (rev 1 → rev 2)

Two reviewers built reference implementations from the Interfaces alone in `/tmp` scratch copies
(T0/T1/T2/T4: 27 new tests green, 253 passed; T3/T5/T6/T7: 32 new tests green after two test fixes, 258
passed), ran G2/G3 against the goldens (identical), and ran 267 mutants, of which 50 survived rev 1;
rev 2 adds the tests that kill them. With the rev-2 literal tests re-extracted from this file, the
review A scratch tree gives 267 passed and the review B tree (with the rev-2 T6 reference) 279 passed.
Rev 3 (the approval fold-in below) changes the references of T3, T4, T5 and T7 and adds tests: with the
rev-3 literal tests the review A tree gives 268 passed and the review B tree 285 passed, and 36 mutants
of the new and changed rules were run, 0 survived.

| Finding | Fix |
|---|---|
| T1: the `fit_platt` closure and its return were under-specified | Rule 3 spells out the closure and returns `.item()` values |
| T1: "pilot name" in the risky check was ambiguous; error paths | Rule 4 names the first element of each `[name, weight]` entry; messages name `DIR` as passed |
| T1: `uncalibrated_threshold or default` mishandles a falsy value; `math` can overflow | Rules 5 and 7 use `is None`; the threshold is a float64 `torch.sigmoid` |
| T1: the rounding of `count` was open to `round` / `ceil` | Rule 6 names `math.floor(f · n + 0.5)` |
| T1: six mutants survived (`a == 0`, count rounding, strict count, member 0 only, first `--data` only) | Six tests appended to `tests/test_calibrate.py`; three known-bads added |
| T2: one member with `ensemble_config` and `uncalibrated` was undefined | Rule 6: refused either way; a case added to the precedence test |
| T2: reason columns, `ensemble_config` pass-through and `demo` were untested | Three tests appended to `tests/test_ensemble.py` |
| T2: two known-bads were behaviourally equivalent | Deleted; three added; rule 3 says the skipped term is an optimisation |
| T2: no latency reference | Acceptance 3 quotes review A's measurement |
| T4: "must be positive" is wrong once 0 is allowed | Rule 3 words the message "must be zero or positive" |
| T4: `ece` weighting and the `p = 1` clamp were not pinned on a miscalibrated case | Two assertions added to `test_ece_and_reliability_literal` |
| T4: five mutants survived (0.5 as positive, per-horizon `a`, precision under a map, merged directories, validation overlap) | Five tests appended to `tests/test_eval_world.py` |
| W3: on the real sets a 20-step window holds a positive only at horizon 20 | New mapping row; W3 judged on the all-transition block and horizon 20; confirmation (6). **Superseded in rev 3:** the all-transition block only, horizon 20 reported and not judged |
| "One helper replaces the three sigmoid sites" spans three tasks | New mapping row |
| T3: the patience fake returned float32 and assumed one validation directory | The fake returns float64; a comment states the assumption |
| T3: per-source validation, the lead-weight clamp and the training-loss lead term were untested | Tests appended to `tests/test_lead_training.py`; rule 5 states the clamp, rule 6 `stopped_epoch = len(history)`; two known-bads added |
| T5: a window with no history and a step with no valid ray were unspecified | Rules 1 and 3 state them |
| T5: empty groups and an empty bootstrap were unspecified | Rules 7–9 state the `None` results |
| T5: `main` left refusals, lead order, counts, `transfer` keys and threads open | Rule 11 states each |
| T5: `main`'s wiring of the verdict and bootstrap, long histories and boundaries were untested | Five tests appended to `tests/test_lead_time.py`; five known-bads added |
| T5: the 0.03 AUC clause of the baseline reproduction cannot hold (different control sample) | Acceptance 2 and the mapping row compare `n`, `p50`, `p90` and counts only |
| T11 step 4 omitted `--leads` | `--leads 1 3 5 10` added |
| T6: `steady_step` test ramp reached 0.8 one step early | `ramp = [0.1 * i for i in range(0, 8)]` |
| T6: the real `v90` (1.017 m/s) is above the 0.8 m/s axis limit; an axis command above it is silently clipped | Axes at `min(v90, max_speed_xy)`, a diagonal flight at `min(v90, √2 · max_speed_xy)`, `ValueError` above the limit; mapping row; T8 step 2 |
| T6: 15 mutants survived | Tests added to `tests/test_braking.py` (38 mutants of the new reference, 0 survive); known-bads extended |
| T7: stray files under `ROOT`, seed order, mean vs median and the markdown mark were untested | Rule 3 states them; tests appended to `tests/test_world_v2_table.py`; two fixture lines; six known-bads added |
| Scratch copies imported the real repo through the editable install | Conventions: `PYTHONPATH=<scratch tree>` |
| Mutation batteries of different tasks can collide in one scratch tree | Conventions: batteries never share a tree at the same time |
| The gated lead and the binding V-L condition were unknown at planning time | T8 step 2 records review B's dry run (B = 2, gated lead 3) |

## Approval fold-in (rev 2 → rev 3)

The user approved the plan on 2026-11-27 with these decisions. Numbers (1)–(9) are the points raised at
approval. Nothing below is open any more; a change needs the user.

| Decision | What changed, and where |
|---|---|
| (1) The lead head sits **alongside** the one-step head | Confirmed as planned (mapping row 1, T3) |
| (2) The arm's validation loss includes the lead term — **on condition** that the lead term and the original terms are logged separately and no cross-arm choice uses the total | T3: `batch_loss(..., return_parts=True)`, four `*_base_loss` / `*_lead_loss` fields per history row, `best_val_base_loss` / `best_val_lead_loss`, two tests changed and one added. T7: `val_base_loss` column that never reads an arm's total; rule 5 states that no loss ranks; one test added. T10 step 3 and T11 step 2 quote the base loss. Mapping row 2 |
| (3) How stage E flies the lead head stays for gate 2, **but fixed now**: the lead-head arm **replaces** the disagreement-weight run in E1 (the budget does not grow), and the lead head gets **its own calibration and its own hover threshold** before it flies | Mapping row 3; T11 step 7 lists exactly what gate 2 and the stage E plan must produce. `calibrate` fits the one-step head only, so the lead head's fit is a stage E task, not a stage W step |
| (4) Range rule: keep the form, compute it **per ray** — the smallest predicted clearance over all rays, using the velocity component along each ray — and **freeze it before training, no tuned constant** | T5 rule 3 and `predicted_clearance`; the rev-2 scalar rule and its `c` are gone; the frame convention is written out and was checked against the simulator (direction error 2e-8 over a flown episode); one test rewritten, four frame cases added; known-bads extended. T8 steps 1, 2 and 4 (formula pre-registered, numbers before any training). Mapping row 4 |
| (5) Cost confirmed; the 6 W2 runs are the first to cut | Order paragraph; T9 |
| (6) W3: **no relabel**. W3 is judged on the all-transition one-step block **only**; horizon 20 is reported, not judged (21 positives cannot carry a verdict); horizons 1, 5, 10 are reported as having no positive | W3 mapping row; T8 step 3; T11 steps 2 and 6. No code changes: `eval-world` computes no verdict |
| (7) Required lead 3 stands; axes at the limit plus a diagonal | Confirmed as planned (T6, T8 step 2) |
| Addition from (7): **the range rule becomes a stage E arm at gate 2**, applied to the model's predicted LiDAR as a clearance cost and to the real observation as a hover trigger; **if no arm beats the rule, the rule arm goes forward and the lead head is dropped** | T8 step 1 writes both sentences into `predictions.md` before any run; T11 step 7; new mapping row |
| (8) Calibration on all four validation directories confirmed; after calibration, **recall is reported at the remapped threshold** — the drop at 0.5 is expected when the map lowers every probability | T4 rule 4: `calibrated.risk_threshold`, `recall_at_risk_threshold`, `precision_at_risk_threshold`; one test added, one changed; T8 step 3 and T11 step 2 |
| (9) Latency (61 ms p95 with 3 members) is **re-measured once the lead head is in the planner** | The planner does not read the lead head in stage W (T2), so the re-measurement is a stage E entry condition: T11 step 7 |
| T4: follow the plan's message wording, update the reference | Review A's `evaluate.py` now says "max_windows must be zero or positive" |
| T5: the bare NumPy `ValueError` for a step with no valid ray is accepted | T5 rule 3 says so |
| Mutation batteries accepted as they stand, **provided each task's battery is run when its diff is accepted** | Conventions, last bullet (T1–T7) |

Dry run of the frozen rule on the baseline (`runs/world-matrix/mixed/seed0`, `val-mpc-challenge`, 169
crash windows; **to be re-measured in T8 step 4, not assumed**): `AUC_early` of the rule at leads 1, 3,
5, 10 = 0.998, 0.943, 0.812, 0.694 (the rev-2 scalar rule had 0.90 at lead 3); the baseline's one-step
head = 0.877, 0.783, 0.646, 0.553. At the gated lead 3 the rule's recall is 0.63 against the baseline's
0.27, its sparse window alarm rate 0.001, and the paired bootstrap of baseline minus rule is −0.16
(−0.21 to −0.12). Pass 3 (beating the rule) is the binding V-L condition, more so than under rev 2.

## Mapping decisions made in this plan (approved 2026-11-27, as changed by the approval fold-in)

| Spec says | Plan does | Why |
|---|---|---|
| W5-L: second head or replacement is "open for the stage W plan" | **Second head** (approved). `GRUWorldModel(lead_steps=k)` adds `self.lead = nn.Linear(128, 1)` next to the unchanged one-step head; one k per model (`train-world --lead-steps K`); arms = 4 configs × k ∈ {5, 10} × 3 seeds = 24 runs beside the 12 one-step runs | The one-step head keeps its label, so W1 calibration, the W3 metrics and the planner's score, survival and hover rule stay per-step. A within-k probability compounded over 10 steps counts one event repeatedly and 0.85 has no meaning for it. A default model has the same `state_dict` keys as today, so old checkpoints load strictly and G3 holds bit for bit. |
| "the label is the only difference" between an arm and its comparison | The arm's training and validation loss add `0.2 ×` the lead-head BCE, so its best epoch and its early stop are chosen on a different loss than the comparison's. **Approved on condition:** the lead term and the original terms are logged separately (`*_base_loss`, `*_lead_loss`, T3 rule 5) and the total is used inside one run only; no choice between arms or configs reads it (T7 rule 5) | Unavoidable with a second head on a shared trunk; disclosed, not fixed. The arm also draws one more layer from the seed's random stream, so its batch order differs from the comparison's. |
| V-L score is read "from the output the planner would use" | Lead head for a model that has one, one-step head otherwise; raw sigmoid, no Platt map | How stage E flies the lead head (alarm → hover) is **not in the spec**; the design is decided with the user at gate 2. **Fixed at approval:** in E1 the lead-head arm **replaces the disagreement-weight run** (the 600-episode budget does not grow), and the lead head gets **its own calibration and its own hover threshold** before it flies (T11 step 7). The maximum over a rollout is rank-equivalent under a Platt map with `a > 0`. |
| Range rule "open to correction" | **Per ray** (approved; replaces the scalar `−(r − c · k / 10)` of rev 2): score = `−min over valid rays i of (r_i − v_i · k / 10)`, with `r_i` the range of ray `i` at the conditioning step, `v_i` the component of the world velocity along that ray's world direction (positive toward the ray, signed) and `k` the lead in 10 Hz steps: the smallest predicted clearance. T5 rule 3 has the frame convention | The user's decision of 2026-11-27: keep the form, compute it per ray, **freeze it before training, no tuned constant**. It is computed in T8 step 4, before T10. |
| (nothing: the rule was a yardstick only) | **The range rule is a stage E arm at gate 2**: applied to the model's predicted LiDAR as a clearance cost and to the real observation as a hover trigger. **If no arm beats the rule, the rule arm goes forward and the lead head is dropped.** Both sentences are pre-registered in `predictions.md` (T8 step 1) | Added by the user at approval: on the dry run the rule ranks crashes better than the learned head at the gated lead. |
| "If the required lead is more than 10" | "More than 10" applies to the required lead `B + 1` | Told to the user 2026-11-27. |
| Pass 4: sparse alarm rate "no higher than the baseline's plus 1 percentage point, and never above 5%" | Mean over the arm's seeds ≤ baseline + 0.01, **and** every seed ≤ 0.05 | "Never" read as per seed. |
| Pass 2 and 3 use "paired episode bootstrap" | One resample of the `val-mpc-challenge` episodes per draw, applied to every model and to the rule; statistic = mean over the arm's seeds of `AUC_early` minus the comparison's seed mean (or the rule's AUC); "beats" = the 2.5th percentile of the difference is above zero | Same bootstrap for the comparison and the rule (told to the user 2026-11-27). |
| V-L "must reproduce the baseline numbers" | The crash-window scores at the crash step on `val-mpc-challenge` must match the replay's `tables.val[L].at_anchor.crash` (`n`, `p50`, `p90` to 1e-4) for L = 1, 3, 5, 10, with 180 episodes, 169 crash, 11 no-crash and 0 label violations, else stop and report (review B: agreement to 2.6e-8; n = 169, 169, 169, 167). AUCs are not compared | Crash windows are deterministic. The replay scored a seeded sample of controls drawn by another rule; the script scores every control step, so the AUCs are different quantities. |
| "planner-like validation set" | The four directories `val-sparse-v2`, `val-challenge-v2`, `val-mpc-sparse`, `val-mpc-challenge` (TL D6: 282 events, V5). Platt parameters are fitted on all four; early stopping uses all four; P1 "both scenarios" pools the two directories of each scenario | `val-mpc-sparse` alone has no collision, so P1 could not be evaluated on it. The ensemble threshold is computed on the two `val-mpc` directories only, as the spec says. |
| W1 threshold key | `calibrate` refuses a checkpoint that already has `collision_a` | A second fit on calibrated logits would silently stack two maps. Exceeds the spec. |
| Shortlist "best 10-step LiDAR skill" | Best among the candidate configs (not `mixed-200k`, not a lead arm) | TL says `mixed-200k` is never a candidate; a reference trained and selected differently should not set the bar either. |
| `episodes.csv` "gains fallback counts by reason" | Columns `fallbacks_no_valid`, `fallbacks_risk`, `fallbacks_non_finite` after `fallbacks` | `compare_nav_episodes.py` reads listed columns only, so G2 is unaffected. |
| (nothing) | `summary.json` gains `mpc_planner` (members, calibration, threshold, weight) | E1 has to show which settings a run flew with. |
| W3: "per-horizon collision metrics at 1/5/10" | Reported at every horizon `eval-world` already has (1, 5, 10, 20), **but on the real sets every collision flag is on an episode's last step, so a 20-step window can hold a positive only at horizon 20 (review A: 0 positives at h1/h5/h10, 21 at h20 over 2434 validation windows; recall is `None` there)**. **Approved: no relabelling.** W3 is judged on the all-transition one-step block **only** (282 positives in 60322 transitions). Horizon 20 is reported and explicitly **not judged** (21 positives cannot carry a verdict); horizons 1, 5 and 10 are reported with the note "0 positives" | The windows end where the episode ends; the fixture in `tests/test_eval_world.py` plants non-terminal flags only to exercise the code. |
| "One helper replaces the three sigmoid sites" | The helper lands in T1, the planner site moves in T2 and the two `evaluate.py` sites in T4 | `evaluate.py` keeps its own all-transition loop because `calibrate` imports from it. |
| "Fly straight at v90 forward and sideways" | Axes at `min(v90, max_speed_xy)`, plus a diagonal flight at `min(v90, √2 · max_speed_xy)`; B is the largest count | The logged `v90` (1.017 m/s, a 3-D speed that includes diagonal motion) is above the 0.8 m/s axis limit, and an axis command above it is silently clipped. |

| W1: recall after calibration | Reported at the checkpoint's remapped threshold (`calibrated.risk_threshold`, strictly above, as the planner hovers) next to the value at 0.5 (T4 rule 4) | Approved: a lower recall at 0.5 after calibration is expected when the map lowers every probability, and is not read as a loss of skill. |

**Confirmed at approval (2026-11-27):** every row above; cost of 24 arm runs + 12 one-step runs + 6 W2
runs, about two 25-minute waves plus W2, with W2 the first to cut; required lead 3. Time rule: if T9
cannot start within the session's time, or T10's timing estimate exceeds 2 hours of wall time for the
batch, W2 is dropped first (recorded in `results.md` as "W2 not run, `--rollout-steps 5` kept") and,
if the estimate still exceeds 2 hours, Claude stops and asks, proposing TL's drop order (the arm on
`mixed+collision+mpc` first, then that row).

## Conventions (every task)

Stage D's conventions (`plan.md` lines 77–99) apply unchanged: WSL Ubuntu from the repo root,
`PY=~/venvs/dreamnav/bin/python`, `.sh` files run with `wsl -d Ubuntu -- bash <file>`, tests as
`$PY -m pytest -q`, goldens in `G=~/dreamnav-golden/p04`, outputs of tests and checks under `/tmp`, Qwen
edits only the files a task lists, one re-delegation then Claude takes over and records it, an
adversarial-review agent and a mutation battery ("Known-bads", run in a scratch copy under `/tmp`) after
each accepted diff, one-line commits without trailers (`Add failing <x> tests`, then `Add <x>`).
Differences for this stage:

- Baseline is **226 passed**. Baseline model `W=runs/world-matrix/mixed/seed0/world.pt`.
- Parking before each delegation: every directory under `data/` (manifests of `data/flights` stay),
  `runs/world-matrix`, and `runs/world-v2-matrix` once it exists, moved to
  `C:\Users\Palomar\Desktop\RL&OC\Project\_parked\`; restored after the diff is back;
  `git status --porcelain -- data runs` must then be empty.
- Layout indices 900000+ (train) and 950000+ (val) are for tests, smokes and timing runs. No test set is
  read before T11 step 6.
- Test files load `scripts/*.py` with the `load(name)` helper from `tests/test_dataset_scripts.py` lines
  12–16 (copied into each new test file, not imported).
- Scripts take `main(argv=None)` and end with `if __name__ == "__main__": sys.exit(main())`.
- In a scratch copy, run with `PYTHONPATH=<scratch tree>` (the venv's editable install points at the real repo).
- Mutation batteries for different tasks never share a tree at the same time.
- When a task's diff is accepted, Claude runs that task's mutation battery (T1–T5, T7; T6 too) against
  the merged tests before closing the task (approval condition: the reviewers' batteries were accepted
  as they stand only on this basis). The battery is the task's "Known-bads" list; a survivor gets a
  test before the task closes, and the count (run / killed) goes to `results.md`.

## T0 — Reference planner, replay files, baseline (Claude)

1. `tests/reference_planner.py`: a verbatim copy of `dreamnav/planner.py` at `8f1e561` with two edits
   only: the class is named `ReferencePlanner` and the import reads `from dreamnav.config import MPCConfig`.
   `diff <(sed 's/ReferencePlanner/CEMPlanner/; s/from dreamnav.config/from .config/' tests/reference_planner.py) dreamnav/planner.py`
   prints nothing.
2. Copy `crash_risk_replay.py`, `crash_risk.json`, `out.txt` from the stage D scratchpad (path in the
   hand-off note) to `$G/replay/`.
3. Confirm the G2 golden holds a hover fallback (W4 needs one): the `mpc` rows of
   `$G/nav-challenge-a/episodes.csv` have a `fallbacks` sum ≥ 1 (seen: layout 2000002 has 1).
4. `$PY -m pytest -q | tail -1` prints `226 passed`.

Commit: `Add reference planner copy for the ensemble tests`.

## T1 — Platt calibration and `dreamnav calibrate` (W1)

Files (Qwen): `dreamnav/model.py` (two new functions), `dreamnav/calibrate.py` (new), `dreamnav/cli.py`.
Tests (Claude): `tests/test_calibrate.py` (new).

### Interfaces

```python
# dreamnav/model.py
def collision_probability(logits, a=1.0, b=0.0)                    # torch.sigmoid(a * logits + b)
def checkpoint_calibration(checkpoint, uncalibrated=False)         # -> (a, b, threshold or None)

# dreamnav/calibrate.py
def one_step_logits(model, episodes)                               # -> (float32 tensor [N], bool array [N])
def fit_platt(logits, labels)                                      # -> (a, b), Python floats
def calibrate(world, data, output, uncalibrated_threshold=None)    # -> dict
def quantile_threshold(member_logits, calibrations, member_thresholds, uncalibrated_threshold=0.85)  # -> dict
def ensemble_threshold(worlds, data, output, uncalibrated_threshold=None)                            # -> dict
```

1. `checkpoint_calibration` returns `(float(checkpoint.get("collision_a", 1.0)),
   float(checkpoint.get("collision_b", 0.0)), checkpoint.get("risk_threshold"))`, each key looked up on its
   own; with `uncalibrated=True` it returns `(1.0, 0.0, None)` whatever the checkpoint holds.
2. `one_step_logits`: teacher-forced one-step collision logits of every transition, in episode order then
   step order. Same loop as the "all transitions" block of `evaluate_world` (`evaluate.py` lines 362–371):
   per `segments(episode)`, hidden state `None` at the segment start, chunks of 128 steps carrying the
   hidden state, under `torch.inference_mode()`. `evaluate.py` is not edited in this task and must not
   import `calibrate` (calibrate imports `validate_config` from it).
3. `fit_platt`: `ValueError` containing `both classes` unless the labels hold a positive and a negative.
   Otherwise, in float64:

   ```python
   z = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
   y = torch.as_tensor(np.asarray(labels), dtype=torch.float64)
   params = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
   optimizer = torch.optim.LBFGS([params], lr=1.0, max_iter=500, tolerance_grad=1e-12,
                                 tolerance_change=1e-15, line_search_fn="strong_wolfe")
   # closure: optimizer.zero_grad(); loss = F.binary_cross_entropy_with_logits(params[0] * z + params[1], y); loss.backward(); return loss
   ```

   one `optimizer.step(closure)`; returns `(params[0].item(), params[1].item())`.
4. Reading validation data (shared by `calibrate` and `ensemble_threshold`; `data` is a path or a list of
   paths; `DIR/val` is read for each, in order). For each directory, in this order:
   `validate_config(checkpoint["env_config"], EnvConfig(**manifest["env_config"]))`; `ValueError` naming
   the directory and containing `risky` if the first element of any `[name, weight]` entry in
   `manifest.get("mix", {}).get("pilots", [])` is `"risky"`; `read_episodes`;
   `train.check_training_input(DIR/val, manifest, episodes)`;
   `ValueError` containing `overlap` if any episode's layout id is in `checkpoint["train_layout_ids"]`.
   Error messages name the directory as passed (`DIR`, not `DIR/val`).
5. `calibrate`, in this order: `ValueError` containing `already exists` if `output` exists (this covers
   `output == world`); load the checkpoint with `load_world_model`; `ValueError` containing
   `already calibrated` if it has `collision_a`; read the data (rule 4); fit; `ValueError` containing
   `not positive` if `a <= 0`. Nothing is written on any refusal. Then `torch.save` to `output` the
   loaded checkpoint dict with every old key unchanged plus
   - `collision_a`, `collision_b`: the fit;
   - `risk_threshold`: `sigmoid(a · logit(t) + b)` with
     `t = MPCConfig().risk_threshold if uncalibrated_threshold is None else uncalibrated_threshold`,
     computed as `torch.sigmoid(torch.tensor(a * math.log(t / (1 - t)) + b, dtype=torch.float64)).item()`
     (no overflow);
   - `calibration`: `{"data": [str(d), ...], "transitions": N, "positives": P, "nll_before": ..,
     "nll_after": .., "uncalibrated_threshold": t}`; the two NLLs are the mean binary cross-entropy of the
     float64 logits at `(1, 0)` and at `(a, b)`.

   Every added value is a Python `float`, `int`, `str` or list of them (a NumPy scalar breaks
   `weights_only=True` loading). Returns `{"collision_a", "collision_b", "risk_threshold"} | calibration`.
6. `quantile_threshold` is pure. `member_logits`: one 1-D array per member, same transitions in the same
   order (`n` each). `f` = mean over members of the fraction of `sigmoid(z) > uncalibrated_threshold`
   (strict). `p` = mean over members of `sigmoid(a_m · z_m + b_m)`.
   - `f == 0`: `risk_threshold` = mean of `member_thresholds`, `rule` = `"member_mean"`.
   - else: `count = max(1, floor(f · n + 0.5))` using `math.floor` (not `round`, not `ceil`); with `s` = `p` sorted descending, `risk_threshold` is the
     midpoint of `s[count − 1]` and `s[count]` (of `s[n − 1]` and `0.0` when `count == n`); `rule` =
     `"quantile"`.

   Returns `{"risk_threshold": float, "rule", "target_fraction": f, "achieved_fraction": mean(p >
   risk_threshold), "transitions": n, "member_count": m}` (Python scalars).
7. `ensemble_threshold`: `ValueError` containing `already exists` if `output` exists; `at least two` for
   fewer than two `worlds`; `not calibrated` for a member without `collision_a`. Data is read per rule 4
   against every member. Calls `quantile_threshold` with each member's `one_step_logits`, `(collision_a,
   collision_b)` and `risk_threshold`, and `t` as in rule 5
   (`MPCConfig().risk_threshold if uncalibrated_threshold is None else uncalibrated_threshold`). Writes with `save_json` and returns the
   `quantile_threshold` dict plus `{"members": [str(w), ...], "data": [str(d), ...],
   "uncalibrated_threshold": t}`.
8. CLI: subcommand `calibrate` with a required mutually exclusive group `--world CKPT` / `--ensemble CKPT
   [CKPT ...]`, required `--data DIR [DIR ...]` and required `--output`. `--world` calls `calibrate`,
   `--ensemble` calls `ensemble_threshold`. Refusals reach the user through the existing
   `parser.error` path (exit code 2).

### Tests (literal; Claude commits these red)

`tests/test_calibrate.py`:

```python
import json
import math
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

from dreamnav.calibrate import calibrate, ensemble_threshold, fit_platt, one_step_logits, quantile_threshold
from dreamnav.config import EnvConfig
from dreamnav.data import read_episodes, segments
from dreamnav.model import GRUWorldModel, checkpoint_calibration, collision_probability, load_world_model


def s(x):
    return 1 / (1 + math.exp(-x))


def save_world(path, seed=0, **extra):
    torch.manual_seed(seed)
    model = GRUWorldModel()
    with torch.no_grad():
        model.collision.weight.mul_(8)                           # spread the logits of an untrained model
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0, 1],
                "val_layout_ids": [1_000_000], "train_transitions": 100, "seed": seed} | extra, path)
    return path


def write_val(root, world=None, slope=3.0, lengths=(80,) * 6, first_id=1_000_100, manifest=None, **override):
    """Flags are drawn from sigmoid(slope * (z - median z)) of the world's own logits; none without a world."""
    directory = root / "val"
    directory.mkdir(parents=True)
    rng = np.random.default_rng(first_id)
    episodes = []
    for length in lengths:
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        changed = np.zeros(length, dtype=bool)
        changed[length // 2] = True
        episodes.append({"observations": obs[:-1], "next_observations": obs[1:],
                         "actions": rng.uniform(-1, 1, (length, 4)).astype(np.float32),
                         "collisions": np.zeros(length, dtype=bool), "goal_changed": changed,
                         "terminated": ended, "truncated": np.zeros(length, dtype=bool),
                         "sensor_validity": np.ones((length, 32), dtype=bool)})
    if world is not None:
        z = one_step_logits(load_world_model(world)[0], episodes)[0].double().numpy()
        flags = rng.random(len(z)) < 1 / (1 + np.exp(-slope * (z - np.median(z))))
        offset = 0
        for ep in episodes:
            ep["collisions"] = flags[offset:offset + len(ep["actions"])]
            offset += len(ep["actions"])
    for index, ep in enumerate(episodes):
        np.savez(directory / f"episode-{index:06d}.npz", layout_id=np.array(first_id + index), **ep)
    config = asdict(EnvConfig()) | override
    (directory / "manifest.json").write_text(json.dumps({"env_config": config, "split": "val"} | (manifest or {})))
    return root


def nll(z, y, a, b):
    p = 1 / (1 + np.exp(-(a * z + b)))
    return float(-np.mean(np.where(y, np.log(p), np.log1p(-p))))


def test_probability_helper_and_checkpoint_keys():
    z = torch.tensor([-2.0, 0.0, 3.0])
    assert torch.equal(collision_probability(z), torch.sigmoid(z))
    torch.testing.assert_close(collision_probability(z, 2.0, -1.0), torch.sigmoid(2 * z - 1))
    assert checkpoint_calibration({}) == (1.0, 0.0, None)
    full = {"collision_a": 2.0, "collision_b": -1.0, "risk_threshold": 0.4}
    assert checkpoint_calibration(full) == (2.0, -1.0, 0.4)
    assert checkpoint_calibration(full, uncalibrated=True) == (1.0, 0.0, None)
    assert checkpoint_calibration({"collision_b": -1.0}) == (1.0, -1.0, None)
    assert checkpoint_calibration({"risk_threshold": 0.4}) == (1.0, 0.0, 0.4)


def test_one_step_logits_match_a_step_by_step_loop(tmp_path):
    world = save_world(tmp_path / "world.pt")
    data = write_val(tmp_path / "v", world, lengths=(300, 40))       # segments of 151 and 149: two chunks each
    model, _ = load_world_model(world)
    episodes = read_episodes(data / "val")
    logits, labels = one_step_logits(model, episodes)
    slow = []
    with torch.inference_mode():
        for ep in episodes:
            for begin, end in segments(ep):
                hidden = None
                for t in range(begin, end):
                    _, logit, hidden = model.step(torch.tensor(ep["observations"][t:t + 1]),
                                                  torch.tensor(ep["actions"][t:t + 1]), hidden)
                    slow.append(float(logit[0]))
    assert logits.dtype == torch.float32 and logits.shape == (340,)
    torch.testing.assert_close(logits, torch.tensor(slow), rtol=0, atol=1e-5)
    assert labels.dtype == bool
    assert np.array_equal(labels, np.concatenate([ep["collisions"] for ep in episodes]))
    assert float(logits.std()) > 0.05                              # the fixture's logits do vary


def test_fit_recovers_known_parameters_and_is_the_optimum():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 200_000)
    y = rng.random(200_000) < 1 / (1 + np.exp(-(0.5 * z - 2)))
    a, b = fit_platt(z, y)
    assert type(a) is float and type(b) is float
    assert a == pytest.approx(0.5, abs=0.03) and b == pytest.approx(-2, abs=0.05)
    for da, db in [(1e-3, 0), (-1e-3, 0), (0, 1e-3), (0, -1e-3)]:
        assert nll(z, y, a, b) <= nll(z, y, a + da, b + db)
    a32, b32 = fit_platt(torch.tensor(z, dtype=torch.float32), torch.tensor(y))
    assert a32 == pytest.approx(a, abs=1e-4) and b32 == pytest.approx(b, abs=1e-4)
    for labels in (np.zeros(100, dtype=bool), np.ones(100, dtype=bool)):
        with pytest.raises(ValueError, match="both classes"):
            fit_platt(z[:100], labels)


def test_calibrate_writes_a_loadable_checkpoint(tmp_path):
    world = save_world(tmp_path / "world.pt")
    data = write_val(tmp_path / "v", world)
    before = torch.load(world, weights_only=True)
    result = calibrate(world, data, tmp_path / "cal.pt")
    model, checkpoint = load_world_model(tmp_path / "cal.pt")       # weights_only=True inside
    a, b, threshold = (checkpoint[key] for key in ("collision_a", "collision_b", "risk_threshold"))
    assert all(type(value) is float for value in (a, b, threshold)) and a > 0
    assert threshold == pytest.approx(s(a * math.log(0.85 / 0.15) + b), abs=1e-12)
    assert checkpoint_calibration(checkpoint) == (a, b, threshold)
    assert set(checkpoint) == set(before) | {"collision_a", "collision_b", "risk_threshold", "calibration"}
    for key, value in before.items():
        if key == "model":
            assert all(torch.equal(tensor, checkpoint["model"][name]) for name, tensor in value.items())
        else:
            assert checkpoint[key] == value
    logits, labels = one_step_logits(model, read_episodes(data / "val"))
    z = logits.double().numpy()
    info = checkpoint["calibration"]
    assert set(info) == {"data", "transitions", "positives", "nll_before", "nll_after", "uncalibrated_threshold"}
    assert info["data"] == [str(data)] and info["transitions"] == 480 and info["positives"] == int(labels.sum())
    assert type(info["transitions"]) is int and type(info["positives"]) is int
    assert 100 < info["positives"] < 380                             # the fixture has both classes
    assert info["nll_before"] == pytest.approx(nll(z, labels, 1, 0), abs=1e-6)
    assert info["nll_after"] == pytest.approx(nll(z, labels, a, b), abs=1e-6)
    assert info["nll_after"] < info["nll_before"] and info["uncalibrated_threshold"] == 0.85
    for da, db in [(1e-3, 0), (-1e-3, 0), (0, 1e-3), (0, -1e-3)]:
        assert nll(z, labels, a, b) <= nll(z, labels, a + da, b + db)
    assert result == {"collision_a": a, "collision_b": b, "risk_threshold": threshold} | info
    assert set(torch.load(world, weights_only=True)) == set(before)  # the source is untouched


def test_calibrate_threshold_argument_and_two_directories(tmp_path):
    world = save_world(tmp_path / "world.pt")
    first = write_val(tmp_path / "v1", world)
    second = write_val(tmp_path / "v2", world, lengths=(40, 40), first_id=1_000_200)
    result = calibrate(world, [first, str(second)], tmp_path / "cal.pt", uncalibrated_threshold=0.5)
    assert result["data"] == [str(first), str(second)] and result["transitions"] == 560
    assert result["uncalibrated_threshold"] == 0.5
    assert result["risk_threshold"] == pytest.approx(s(result["collision_b"]), abs=1e-12)   # logit(0.5) = 0
    model, _ = load_world_model(world)
    z1, y1 = one_step_logits(model, read_episodes(first / "val"))
    z2, y2 = one_step_logits(model, read_episodes(second / "val"))
    a, b = fit_platt(torch.cat([z1, z2]), np.concatenate([y1, y2]))
    assert result["collision_a"] == pytest.approx(a, abs=1e-6) and result["collision_b"] == pytest.approx(b, abs=1e-6)


def test_calibrate_refusals_write_nothing(tmp_path):
    world = save_world(tmp_path / "world.pt")
    good = write_val(tmp_path / "good", world)
    mix = {"mix": {"pilots": [["risky", 0.6], ["guided", 0.4]]}}
    cases = [(write_val(tmp_path / "risky", world, first_id=1_000_200, manifest=mix), "risky"),
             (write_val(tmp_path / "test", world, first_id=1_000_300, manifest={"split": "test"}), "test-split"),
             (write_val(tmp_path / "evalonly", world, first_id=1_000_400, manifest={"eval_only": True}), "eval_only"),
             (write_val(tmp_path / "overlap", world, first_id=0), "overlap"),
             (write_val(tmp_path / "negative", world, slope=-3.0, first_id=1_000_500), "not positive"),
             (write_val(tmp_path / "noflags", None, first_id=1_000_600), "both classes"),
             (write_val(tmp_path / "config", world, first_id=1_000_700, lidar_range=4.0), "mismatch")]
    for directory, message in cases:
        output = tmp_path / f"{directory.name}.pt"
        with pytest.raises(ValueError, match=message):
            calibrate(world, directory, output)
        assert not output.exists()
    for directory, message in cases[:2]:                             # a later directory is checked too
        with pytest.raises(ValueError, match=message) as error:
            calibrate(world, [good, directory], tmp_path / "second.pt")
        assert str(directory) in str(error.value) and not (tmp_path / "second.pt").exists()
    calibrate(world, good, tmp_path / "cal.pt")
    for source, output, message in [(world, tmp_path / "cal.pt", "already exists"), (world, world, "already exists"),
                                    (tmp_path / "cal.pt", tmp_path / "twice.pt", "already calibrated")]:
        with pytest.raises(ValueError, match=message):
            calibrate(source, good, output)
    assert not (tmp_path / "twice.pt").exists()
    assert "collision_a" not in torch.load(world, weights_only=True)


def test_quantile_threshold_literal():
    calibrations, thresholds = [(1.0, -1.0), (2.0, 0.0)], [0.3, 0.5]
    first = np.array([3, 3, 2] + [0] * 7, dtype=float)               # sigmoid(3) = .953, sigmoid(2) = .881
    second = np.array([3] + [0] * 9, dtype=float)
    result = quantile_threshold([first, second], calibrations, thresholds)
    assert set(result) == {"risk_threshold", "rule", "target_fraction", "achieved_fraction", "transitions", "member_count"}
    assert result["rule"] == "quantile" and result["transitions"] == 10 and result["member_count"] == 2
    assert type(result["risk_threshold"]) is float and type(result["transitions"]) is int
    assert result["target_fraction"] == pytest.approx(0.2)           # mean of .3 and .1
    assert result["risk_threshold"] == pytest.approx(((s(2) + 0.5) / 2 + (s(1) + 0.5) / 2) / 2, abs=1e-9)
    assert result["achieved_fraction"] == pytest.approx(0.2)
    tied = quantile_threshold([np.array([3, 3, 3] + [0] * 7, dtype=float), second], calibrations, thresholds)
    assert tied["target_fraction"] == pytest.approx(0.2)             # mean of .3 and .1: count 2
    assert tied["risk_threshold"] == pytest.approx((s(2) + 0.5) / 2, abs=1e-9)   # 2nd and 3rd are tied
    assert tied["achieved_fraction"] == pytest.approx(0.1)           # strict >
    other = quantile_threshold([first, np.array([3, 3] + [0] * 8, dtype=float)], calibrations, thresholds,
                               uncalibrated_threshold=0.9)           # sigmoid(2) is now below t
    assert other["target_fraction"] == pytest.approx(0.2)
    assert other["risk_threshold"] == pytest.approx(((s(2) + s(6)) / 2 + (s(1) + 0.5) / 2) / 2, abs=1e-9)
    none = quantile_threshold([np.zeros(10), np.zeros(10)], calibrations, thresholds)
    assert none["rule"] == "member_mean" and none["risk_threshold"] == pytest.approx(0.4)
    assert none["target_fraction"] == 0.0 and none["achieved_fraction"] == 0.0
    every = quantile_threshold([np.full(4, 3.0), np.full(4, 3.0)], calibrations, thresholds)
    assert every["target_fraction"] == 1.0 and every["achieved_fraction"] == 1.0
    assert every["risk_threshold"] == pytest.approx((s(2) + s(6)) / 4, abs=1e-9)   # midpoint with 0.0


def test_ensemble_threshold_file_and_refusals(tmp_path):
    members = [save_world(tmp_path / f"c{i}.pt", seed=i, collision_a=1.5, collision_b=-0.5 - i,
                          risk_threshold=0.3 + 0.1 * i) for i in range(2)]
    data = write_val(tmp_path / "v", members[0])
    output = tmp_path / "ensemble.json"
    result = ensemble_threshold(members, data, output, uncalibrated_threshold=0.05)
    assert json.loads(output.read_text()) == result
    logits = [one_step_logits(load_world_model(m)[0], read_episodes(data / "val"))[0].double().numpy() for m in members]
    expected = quantile_threshold(logits, [(1.5, -0.5), (1.5, -1.5)], [0.3, 0.4], uncalibrated_threshold=0.05)
    assert expected["rule"] == "quantile"                            # the fixture exercises the quantile branch
    assert set(result) == set(expected) | {"members", "data", "uncalibrated_threshold"}
    assert result["members"] == [str(m) for m in members] and result["data"] == [str(data)]
    assert result["uncalibrated_threshold"] == 0.05 and result["rule"] == "quantile"
    assert result["transitions"] == 480 and result["member_count"] == 2
    for key in ("risk_threshold", "target_fraction", "achieved_fraction"):
        assert result[key] == pytest.approx(expected[key], abs=1e-6)
    default = ensemble_threshold(members, data, tmp_path / "default.json")
    assert default["uncalibrated_threshold"] == 0.85
    plain = save_world(tmp_path / "plain.pt", seed=5)
    risky = write_val(tmp_path / "risky", members[0], first_id=1_000_200, manifest={"mix": {"pilots": [["risky", 1.0]]}})
    for worlds, directory, target, message in [(members[:1], data, "one.json", "at least two"),
                                               ([members[0], plain], data, "plain.json", "not calibrated"),
                                               (members, risky, "risky.json", "risky"),
                                               (members, data, "ensemble.json", "already exists")]:
        with pytest.raises(ValueError, match=message):
            ensemble_threshold(worlds, directory, tmp_path / target)
    assert not any((tmp_path / name).exists() for name in ("one.json", "plain.json", "risky.json"))


def test_cli_calibrate(tmp_path):
    world = save_world(tmp_path / "world.pt")
    data = write_val(tmp_path / "v", world)
    run = lambda *arguments: subprocess.run([sys.executable, "-m", "dreamnav", "calibrate", *arguments],
                                            capture_output=True, text=True)
    done = run("--world", str(world), "--data", str(data), "--output", str(tmp_path / "cal.pt"))
    assert done.returncode == 0, done.stderr
    assert "collision_a" in load_world_model(tmp_path / "cal.pt")[1]
    again = run("--world", str(world), "--data", str(data), "--output", str(tmp_path / "cal.pt"))
    assert again.returncode == 2 and "already exists" in again.stderr
    members = [str(save_world(tmp_path / f"c{i}.pt", seed=i, collision_a=1.5, collision_b=-0.5, risk_threshold=0.3))
               for i in range(2)]
    done = run("--ensemble", *members, "--data", str(data), "--output", str(tmp_path / "e.json"))
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "e.json").read_text())["members"] == members
    both = run("--world", str(world), "--ensemble", *members, "--data", str(data), "--output", str(tmp_path / "x"))
    assert both.returncode == 2 and not (tmp_path / "x").exists()


def test_a_zero_is_refused(tmp_path, monkeypatch):
    import dreamnav.calibrate as module
    world = save_world(tmp_path / "world.pt")
    data = write_val(tmp_path / "v", world)
    monkeypatch.setattr(module, "fit_platt", lambda logits, labels: (0.0, 0.5))
    with pytest.raises(ValueError, match="not positive"):
        module.calibrate(world, data, tmp_path / "zero.pt")
    assert not (tmp_path / "zero.pt").exists()


def test_uncalibrated_count_is_strict():
    result = quantile_threshold([np.zeros(10), np.zeros(10)], [(1.0, -1.0), (2.0, 0.0)], [0.3, 0.5],
                                uncalibrated_threshold=0.5)                       # sigmoid(0) == 0.5 exactly
    assert result["rule"] == "member_mean" and result["target_fraction"] == 0.0


def test_count_rounds_to_nearest_not_up():
    logits = [np.array([3, 3] + [0] * 8, dtype=float), np.array([3] + [0] * 9, dtype=float),
              np.array([3] + [0] * 9, dtype=float)]                               # f * n = 4/3 -> count 1
    result = quantile_threshold(logits, [(1.0, 0.0)] * 3, [0.5] * 3)
    assert result["target_fraction"] == pytest.approx(4 / 30) and result["member_count"] == 3
    assert result["risk_threshold"] == pytest.approx((s(3) + (s(3) + 1) / 3) / 2, abs=1e-9)


def test_count_rounds_half_up():
    logits = [np.array([3, 3, 3] + [0] * 7, dtype=float), np.array([3, 3] + [0] * 8, dtype=float)]   # f * n = 2.5 -> 3
    result = quantile_threshold(logits, [(1.0, 0.0)] * 2, [0.5] * 2)
    assert result["target_fraction"] == pytest.approx(0.25)
    assert result["risk_threshold"] == pytest.approx(((s(3) + 0.5) / 2 + 0.5) / 2, abs=1e-9)


def test_ensemble_checks_every_member(tmp_path):
    members = [save_world(tmp_path / "c0.pt", seed=0, collision_a=1.5, collision_b=-0.5, risk_threshold=0.3),
               save_world(tmp_path / "c1.pt", seed=1, collision_a=1.5, collision_b=-0.5, risk_threshold=0.3,
                          train_layout_ids=[1_000_100])]
    data = write_val(tmp_path / "v", members[0])
    with pytest.raises(ValueError, match="overlap"):
        ensemble_threshold(members, data, tmp_path / "e.json")
    assert not (tmp_path / "e.json").exists()


def test_cli_passes_every_data_directory(tmp_path):
    world = save_world(tmp_path / "world.pt")
    first = write_val(tmp_path / "v1", world)
    second = write_val(tmp_path / "v2", world, lengths=(40, 40), first_id=1_000_200)
    done = subprocess.run([sys.executable, "-m", "dreamnav", "calibrate", "--world", str(world), "--data", str(first),
                           str(second), "--output", str(tmp_path / "cal.pt")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert load_world_model(tmp_path / "cal.pt")[1]["calibration"]["data"] == [str(first), str(second)]
```

### Acceptance

1. `tests/test_calibrate.py` passes; full suite passes; no existing test file is edited.
2. `git diff --stat` touches only the three files. `evaluate.py`, `planner.py` and `train.py` are
   byte-identical (their sigmoid sites move to the helper in T2 and T4).
3. Known-bads: hidden state not reset at a segment start; hidden state not carried across a 128 chunk;
   `collision_a` stored as a 0-d tensor or NumPy float; threshold from `MPCConfig` when
   `uncalibrated_threshold` is given; threshold `sigmoid(a · t + b)` (no logit); `a <= 0` accepted;
   `a < 0` only refused (`a == 0` slips); output written before the `a` check; risky check on the first
   directory only; overlap against `val_layout_ids`; `calibration.positives` as `numpy.int64`;
   `quantile_threshold` with `>=` for the uncalibrated count; `count = ceil(f · n)`; threshold `s[count]`
   (no midpoint); member-mean of thresholds used when `f > 0`; mean of member logits, not of calibrated
   probabilities; `ensemble_threshold` accepting an uncalibrated member; `--ensemble` routed to `calibrate`;
   count by `round` (banker's) or `int`; data checked against member 0 only; CLI passing the first
   `--data` only.

Commits: `Add failing calibration tests`, `Add Platt calibration and the calibrate command`.

## T2 — Ensemble planner, threshold precedence, fallback reasons (W4)

Files (Qwen): `dreamnav/planner.py`, `dreamnav/evaluate.py` (`Controller`, `run_episode`, `evaluate`
only), `dreamnav/cli.py`.
Tests (Claude): `tests/test_ensemble.py` (new). `tests/reference_planner.py` is read-only.

### Interfaces

```python
class CEMPlanner:
    def __init__(self, model, env_config, config=None, seed=0, calibration=None, risk_threshold=None,
                 disagreement_weight=0.0)
    # attributes: models (list), model (= models[0]), calibration (list of (a, b) float tuples),
    # risk_threshold (float), disagreement_weight (float), hiddens (list), hidden (property = hiddens[0]),
    # fallbacks (int), fallback_reasons (dict), last_predictions, mean, previous_action

class Controller:
    def __init__(self, name, config, checkpoint=None, mpc_config=None, seed=0, uncalibrated=False,
                 ensemble_config=None, disagreement_weight=0.0)
    # new attribute: mpc_planner (dict for "mpc", else None)

def evaluate(config, output, controllers, world=None, ppo=None, mpc_config=None, episodes=30, seed=0,
             split="test", layout_offset=0, log_episodes=None, log_transitions=None, allow_reserved=False,
             uncalibrated=False, ensemble_config=None, disagreement_weight=0.0)
```

1. `model` is one module or a list of modules (`m` members). `calibration` is `None` (identity for every
   member) or a list of `m` pairs, else `ValueError` containing `calibration`. `risk_threshold=None`
   means `self.config.risk_threshold`. Device and generator come from member 0.
2. `reset()` sets `hiddens = [None] * m` and `fallback_reasons = {"non_finite_observation": 0,
   "no_valid_candidate": 0, "risk_above_threshold": 0}` beside today's fields.
   `observe_transition` steps every member's own hidden state; a goal change resets all of them.
3. `_rollout(observation, actions)` runs today's loop once per member, on that member's model, hidden
   state and own predictions, with `risk = collision_probability(logits, a_m, b_m)` in place of the
   sigmoid and the same NaN-to-1 handling. Each member yields its raw score (before the `-inf` step),
   its `valid` mask, its predictions and its risks. Then:
   - `score` = mean over members of the raw scores (`torch.stack(...).mean(0)`);
   - if `disagreement_weight != 0` and `m > 1`: subtract `disagreement_weight ×` the population standard
     deviation over members of the (already `nan_to_num`-ed) predicted ranges `[..., :32]`, averaged over
     horizon and rays (`torch.stack(ranges).std(0, unbiased=False).mean((1, 2))`); otherwise the term is
     skipped (an optimisation: it would be zero);
   - `score[~valid] = -inf` with `valid` = valid under every member;
   - returns `(score, predictions of member 0, mean over members of the risks)`.
4. `act()` is today's method with `best_risk > self.risk_threshold`. The three fallback exits add one to
   `fallbacks` and to their reason: non-finite observation → `non_finite_observation`; no sequence found →
   `no_valid_candidate`; risk above threshold → `risk_above_threshold`.
5. **Equality.** One member, identity calibration, `disagreement_weight` 0 or not, default threshold:
   actions, `last_predictions`, `fallbacks`, `mean` and `hidden` are bit-identical to `ReferencePlanner`
   for the same seed and inputs.
6. `Controller` for `"mpc"`: `checkpoint` is a path or a list of paths (a list of one is a single model).
   Each is loaded with `load_world_model` and checked with `validate_config`. Calibration of member `i` =
   `checkpoint_calibration(metadata_i, uncalibrated)[:2]`. Threshold:
   - one member: `checkpoint_calibration(metadata, uncalibrated)[2]` (so `None` → `MPCConfig` value);
     `ensemble_config` given → `ValueError` containing `ensemble-config`. `ensemble_config` with one
     member is refused whether or not `uncalibrated` is set;
   - several members and `uncalibrated`: `None` (the `MPCConfig` value); `ensemble_config` is not read;
   - several members otherwise: `ensemble_config` is required (`ValueError` containing `ensemble-config`),
     a JSON file as written by `ensemble_threshold`; `len(json["members"]) != m` → `ValueError`
     containing `members`; threshold = `json["risk_threshold"]`.

   `training_transitions` is member 0's. `mpc_planner = {"members": [str(path), ...], "calibration":
   [[a, b], ...], "risk_threshold": planner.risk_threshold, "uncalibrated": bool,
   "disagreement_weight": float}`.
7. `run_episode` rows gain, directly after `fallbacks`: `fallbacks_no_valid`, `fallbacks_risk`,
   `fallbacks_non_finite` (0 for a controller without a planner).
8. `evaluate` passes the three new arguments to the `"mpc"` controller only; `world` may be a path or a
   list; `summary.json` gains the key `mpc_planner` (the controller's dict, `None` when `"mpc"` did not fly).
9. CLI: `--world` becomes `nargs="+"` on `evaluate` and `demo`; `planner_args` adds `--uncalibrated`
   (`store_true`), `--ensemble-config`, `--disagreement-weight` (`float`, default `0.0`); both commands
   pass them through.

### Tests (literal; Claude commits these red)

`tests/test_ensemble.py`:

```python
import copy
import csv
import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.evaluate import Controller, evaluate
from dreamnav.model import GRUWorldModel
from dreamnav.planner import CEMPlanner

_spec = importlib.util.spec_from_file_location("reference_planner", Path(__file__).parent / "reference_planner.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
ReferencePlanner = _module.ReferencePlanner

SMALL = dict(horizon=4, candidates=16, elites=4, iterations=2)
ZERO = {"non_finite_observation": 0, "no_valid_candidate": 0, "risk_above_threshold": 0}


def make_model(seed, collision_bias=None, edit=None):
    torch.manual_seed(seed)
    model = GRUWorldModel()
    with torch.no_grad():
        if collision_bias is not None:
            model.collision.bias.fill_(collision_bias)
        if edit is not None:
            edit(model)
    return model


def observation(k):
    obs = np.zeros(44, dtype=np.float32)
    obs[:32] = 2
    obs[41] = 3 - 0.1 * k
    return obs


def fly(planner, steps=12, switch=6):
    trace = []
    for k in range(steps):
        obs = observation(k)
        action = planner.act(obs)
        predictions = planner.last_predictions
        trace.append((action.copy(), None if predictions is None else predictions.copy(), planner.fallbacks))
        planner.observe_transition(obs, action, goal_changed=k == switch)
    return trace


def same(trace, reference):
    assert len(trace) == len(reference)
    for (action, predictions, fallbacks), (ref_action, ref_predictions, ref_fallbacks) in zip(trace, reference):
        assert np.array_equal(action, ref_action) and fallbacks == ref_fallbacks
        assert (predictions is None) == (ref_predictions is None)
        assert predictions is None or np.array_equal(predictions, ref_predictions)


def nan_delta(model):
    model.delta.bias.fill_(float("nan"))


CASES = [(dict(), None), (dict(collision_bias=5.0), "risk_above_threshold"), (dict(edit=nan_delta), "no_valid_candidate")]


@pytest.mark.parametrize("arguments, reason", CASES)
def test_one_member_is_bit_identical_to_the_reference(arguments, reason):
    torch.set_num_threads(1)
    planner = CEMPlanner(make_model(7, **arguments), EnvConfig(), MPCConfig(**SMALL), seed=3)
    reference = ReferencePlanner(make_model(7, **arguments), EnvConfig(), MPCConfig(**SMALL), seed=3)
    trace, expected = fly(planner), fly(reference)
    same(trace, expected)
    assert torch.equal(planner.hidden, reference.hidden) and torch.equal(planner.mean, reference.mean)
    assert planner.risk_threshold == 0.85 and planner.calibration == [(1.0, 0.0)] and len(planner.models) == 1
    if reason is None:
        assert planner.fallbacks == 0 and planner.fallback_reasons == ZERO
        assert any(action.any() for action, _, _ in trace)           # the fixture really plans
    else:
        assert planner.fallbacks == 12 and planner.fallback_reasons == ZERO | {reason: 12}
    planner.reset()
    assert planner.fallback_reasons == ZERO and planner.hidden is None and planner.hiddens == [None]


def test_non_finite_observation_is_its_own_reason():
    planner = CEMPlanner(make_model(7), EnvConfig(), MPCConfig(**SMALL))
    obs = observation(0)
    obs[3] = np.nan
    assert not planner.act(obs).any()
    assert planner.fallbacks == 1 and planner.fallback_reasons == ZERO | {"non_finite_observation": 1}


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_two_identical_members_equal_the_reference(weight):
    torch.set_num_threads(1)
    model = make_model(7)
    planner = CEMPlanner([model, copy.deepcopy(model)], EnvConfig(), MPCConfig(**SMALL), seed=3,
                         disagreement_weight=weight)
    reference = ReferencePlanner(make_model(7), EnvConfig(), MPCConfig(**SMALL), seed=3)
    same(fly(planner), fly(reference))
    assert torch.equal(planner.hiddens[1], reference.hidden)


def pair():
    def shifted(model):
        model.delta.bias[:32].fill_(0.01)                            # ranges drift by 1 cm per step
    return make_model(7), make_model(8, edit=shifted)


def prepared(models, **arguments):
    planner = CEMPlanner(models, EnvConfig(), MPCConfig(**SMALL), seed=0, **arguments)
    for k in range(2):
        planner.observe_transition(observation(k), np.full(4, 0.1, dtype=np.float32))
    return planner


def candidates():
    return torch.randn((16, 4, 4), generator=torch.Generator().manual_seed(1)).clamp(-1, 1)


def test_members_roll_out_on_their_own_predictions_and_are_averaged():
    torch.set_num_threads(1)
    first, second = pair()
    obs, actions = torch.as_tensor(observation(2)), candidates()
    s1, p1, r1 = prepared(first)._rollout(obs, actions)
    s2, p2, r2 = prepared(second)._rollout(obs, actions)
    assert torch.isfinite(s1).all() and torch.isfinite(s2).all() and not torch.allclose(s1, s2)
    both = prepared([first, second])
    assert len(both.hiddens) == 2 and both.hidden is both.hiddens[0]
    assert torch.equal(both.hiddens[0], prepared(first).hidden)
    assert torch.equal(both.hiddens[1], prepared(second).hidden)
    score, predictions, risks = both._rollout(obs, actions)
    torch.testing.assert_close(score, (s1 + s2) / 2, rtol=0, atol=1e-5)
    torch.testing.assert_close(risks, (r1 + r2) / 2, rtol=0, atol=1e-6)
    assert torch.equal(predictions, p1)                              # member 0's forecasts are the ones drawn
    term = (p1[..., :32] - p2[..., :32]).abs().div(2).mean((1, 2))   # population std of two values
    assert (term > 1e-3).all()
    weighted, _, _ = prepared([first, second], disagreement_weight=0.5)._rollout(obs, actions)
    torch.testing.assert_close(weighted, (s1 + s2) / 2 - 0.5 * term, rtol=0, atol=1e-5)
    alone, _, _ = prepared(first, disagreement_weight=0.5)._rollout(obs, actions)
    assert torch.equal(alone, s1)                                    # one member: the term is skipped
    both.observe_transition(observation(2), np.zeros(4, dtype=np.float32), goal_changed=True)
    assert both.hiddens == [None, None]


def test_a_candidate_must_be_valid_under_every_member():
    def jump(model):
        model.delta.bias[41] = 1.0                                   # goal offset jumps 1 m: implausible
    good, bad = make_model(7), make_model(8, edit=jump)
    for models in ([good, bad], [bad, good]):
        planner = prepared(models, disagreement_weight=0.5)
        score, _, _ = planner._rollout(torch.as_tensor(observation(2)), candidates())
        assert torch.isinf(score).all() and (score < 0).all()
        assert not planner.act(observation(2)).any()
        assert planner.fallbacks == 1 and planner.fallback_reasons == ZERO | {"no_valid_candidate": 1}


def test_hover_rule_uses_the_member_mean_risk_and_the_given_threshold():
    low, high = make_model(7, collision_bias=-5.0), make_model(8, collision_bias=5.0)   # mean risk about 0.5
    for models in ([low, high], [high, low]):
        for threshold, fallbacks in [(0.6, 0), (0.4, 1)]:
            planner = prepared(models, risk_threshold=threshold)
            planner.act(observation(2))
            assert planner.fallbacks == fallbacks
            assert planner.fallback_reasons == ZERO | {"risk_above_threshold": fallbacks}
    assert CEMPlanner(low, EnvConfig(), MPCConfig(risk_threshold=0.3, **SMALL)).risk_threshold == 0.3
    assert CEMPlanner(low, EnvConfig(), MPCConfig(risk_threshold=0.3, **SMALL), risk_threshold=0.7).risk_threshold == 0.7


def test_calibration_is_applied_per_member():
    first, second = pair()
    obs, actions = torch.as_tensor(observation(2)), candidates()
    s_raw, _, raw = prepared(first)._rollout(obs, actions)
    s_cal, _, calibrated = prepared(first, calibration=[(2.0, -1.0)])._rollout(obs, actions)
    torch.testing.assert_close(calibrated, torch.sigmoid(2 * torch.logit(raw) - 1), rtol=0, atol=1e-6)
    assert not torch.allclose(s_cal, s_raw)                          # the score uses the calibrated risk
    _, _, r2 = prepared(second, calibration=[(0.5, 1.0)])._rollout(obs, actions)
    _, _, both = prepared([first, second], calibration=[(2.0, -1.0), (0.5, 1.0)])._rollout(obs, actions)
    torch.testing.assert_close(both, (calibrated + r2) / 2, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="calibration"):
        CEMPlanner([first, second], EnvConfig(), calibration=[(1.0, 0.0)])


def save(path, seed, **extra):
    torch.save({"model": make_model(seed).state_dict(), "env_config": asdict(EnvConfig()),
                "train_transitions": 100 + seed, "train_layout_ids": [0], "val_layout_ids": [1_000_000]} | extra, path)
    return path


def test_controller_threshold_precedence(tmp_path):
    plain = save(tmp_path / "plain.pt", 1)
    calibrated = save(tmp_path / "cal.pt", 2, collision_a=2.0, collision_b=-1.0, risk_threshold=0.4)
    other = save(tmp_path / "other.pt", 3, collision_a=0.5, collision_b=1.0, risk_threshold=0.6)
    config = tmp_path / "ensemble.json"
    config.write_text(json.dumps({"members": [str(calibrated), str(other)], "risk_threshold": 0.2}))
    three = tmp_path / "three.json"
    three.write_text(json.dumps({"members": ["a", "b", "c"], "risk_threshold": 0.2}))

    def planner(checkpoint, **arguments):
        return Controller("mpc", EnvConfig(), checkpoint, MPCConfig(**SMALL), **arguments).planner

    one = planner(plain)
    assert one.risk_threshold == 0.85 and one.calibration == [(1.0, 0.0)] and len(one.models) == 1
    one = planner([str(calibrated)])
    assert one.risk_threshold == 0.4 and one.calibration == [(2.0, -1.0)]
    one = planner(calibrated, uncalibrated=True)
    assert one.risk_threshold == 0.85 and one.calibration == [(1.0, 0.0)]
    two = planner([calibrated, other], ensemble_config=config, disagreement_weight=0.5)
    assert two.risk_threshold == 0.2 and two.calibration == [(2.0, -1.0), (0.5, 1.0)]
    assert len(two.models) == 2 and two.disagreement_weight == 0.5
    two = planner([calibrated, other], uncalibrated=True)
    assert two.risk_threshold == 0.85 and two.calibration == [(1.0, 0.0), (1.0, 0.0)]
    two = planner([calibrated, other], uncalibrated=True, ensemble_config=config)
    assert two.risk_threshold == 0.85
    for checkpoint, arguments, message in [([calibrated, other], {}, "ensemble-config"),
                                           ([calibrated, other], {"ensemble_config": three}, "members"),
                                           (calibrated, {"ensemble_config": config}, "ensemble-config"),
                                           (calibrated, {"ensemble_config": config, "uncalibrated": True}, "ensemble-config")]:
        with pytest.raises(ValueError, match=message):
            planner(checkpoint, **arguments)
    controller = Controller("mpc", EnvConfig(), [calibrated, other], MPCConfig(**SMALL), ensemble_config=config)
    assert controller.training_transitions == 102
    assert controller.mpc_planner == {"members": [str(calibrated), str(other)], "calibration": [[2.0, -1.0], [0.5, 1.0]],
                                      "risk_threshold": 0.2, "uncalibrated": False, "disagreement_weight": 0.0}
    assert Controller("guided", EnvConfig()).mpc_planner is None


def csv_rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def test_evaluate_flies_an_ensemble_and_reports_fallback_reasons(tmp_path):
    first, second = save(tmp_path / "a.pt", 1), save(tmp_path / "b.pt", 2)
    mpc = MPCConfig(horizon=3, candidates=8, elites=2, iterations=1)
    result = evaluate(EnvConfig(max_steps=30), tmp_path / "out", ["guided", "mpc"], world=[first, second],
                      mpc_config=mpc, episodes=1, split="train", layout_offset=900_010, uncalibrated=True,
                      disagreement_weight=0.5)
    rows = csv_rows(tmp_path / "out/episodes.csv")
    header = list(rows[0])
    start = header.index("fallbacks")
    assert header[start:start + 5] == ["fallbacks", "fallbacks_no_valid", "fallbacks_risk", "fallbacks_non_finite",
                                       "training_transitions"]
    for row in rows:
        parts = [int(row[key]) for key in ("fallbacks_no_valid", "fallbacks_risk", "fallbacks_non_finite")]
        assert sum(parts) == int(row["fallbacks"])
    assert rows[0]["fallbacks"] == "0"                               # guided
    saved = json.loads((tmp_path / "out/summary.json").read_text())
    assert saved["mpc_planner"] == result["mpc_planner"] == {
        "members": [str(first), str(second)], "calibration": [[1.0, 0.0], [1.0, 0.0]], "risk_threshold": 0.85,
        "uncalibrated": True, "disagreement_weight": 0.5}
    single = evaluate(EnvConfig(max_steps=30), tmp_path / "one", ["mpc"], world=str(first), mpc_config=mpc,
                      episodes=1, split="train", layout_offset=900_010)
    assert single["mpc_planner"]["members"] == [str(first)]
    assert evaluate(EnvConfig(max_steps=30), tmp_path / "g", ["guided"], episodes=1, split="train",
                    layout_offset=900_010)["mpc_planner"] is None
    with pytest.raises(ValueError, match="ensemble-config"):
        evaluate(EnvConfig(max_steps=30), tmp_path / "bad", ["mpc"], world=[first, second], mpc_config=mpc,
                 episodes=1, split="train", layout_offset=900_010)


def test_cli_takes_several_worlds(tmp_path):
    first, second = save(tmp_path / "a.pt", 1), save(tmp_path / "b.pt", 2)
    base = [sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc", "--max-steps", "20",
            "--episodes", "1", "--split", "train", "--layout-offset", "900010", "--horizon", "3",
            "--candidates", "8", "--elites", "2", "--iterations", "1"]
    done = subprocess.run(base + ["--world", str(first), str(second), "--uncalibrated", "--disagreement-weight", "0.5",
                                  "--output", str(tmp_path / "out")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    planner = json.loads((tmp_path / "out/summary.json").read_text())["mpc_planner"]
    assert planner["members"] == [str(first), str(second)] and planner["disagreement_weight"] == 0.5
    refused = subprocess.run(base + ["--world", str(first), str(second), "--output", str(tmp_path / "no")],
                             capture_output=True, text=True)
    assert refused.returncode == 2 and "ensemble-config" in refused.stderr


def save_model(path, model, **extra):
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_transitions": 100,
                "train_layout_ids": [0], "val_layout_ids": [1_000_000]} | extra, path)
    return path


def test_fallback_columns_carry_their_own_reason(tmp_path):
    mpc = MPCConfig(horizon=3, candidates=8, elites=2, iterations=1)
    for name, model, column in [("risk", make_model(1, collision_bias=5.0), "fallbacks_risk"),
                                ("invalid", make_model(1, edit=nan_delta), "fallbacks_no_valid")]:
        world = save_model(tmp_path / f"{name}.pt", model)
        evaluate(EnvConfig(max_steps=30), tmp_path / name, ["mpc"], world=world, mpc_config=mpc, episodes=1,
                 split="train", layout_offset=900_010)
        row = csv_rows(tmp_path / name / "episodes.csv")[0]
        assert int(row["fallbacks"]) > 0 and row[column] == row["fallbacks"]


def test_evaluate_and_cli_pass_the_ensemble_config(tmp_path):
    first = save(tmp_path / "a.pt", 1, collision_a=2.0, collision_b=-1.0, risk_threshold=0.4)
    second = save(tmp_path / "b.pt", 2, collision_a=0.5, collision_b=1.0, risk_threshold=0.6)
    config = tmp_path / "ensemble.json"
    config.write_text(json.dumps({"members": [str(first), str(second)], "risk_threshold": 0.2}))
    mpc = MPCConfig(horizon=3, candidates=8, elites=2, iterations=1)
    result = evaluate(EnvConfig(max_steps=20), tmp_path / "out", ["mpc"], world=[first, second], mpc_config=mpc,
                      episodes=1, split="train", layout_offset=900_010, ensemble_config=config)
    assert result["mpc_planner"]["risk_threshold"] == 0.2
    assert result["mpc_planner"]["calibration"] == [[2.0, -1.0], [0.5, 1.0]]
    done = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc", "--max-steps", "20",
                           "--episodes", "1", "--split", "train", "--layout-offset", "900010", "--horizon", "3",
                           "--candidates", "8", "--elites", "2", "--iterations", "1", "--world", str(first), str(second),
                           "--ensemble-config", str(config), "--output", str(tmp_path / "cli")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "cli/summary.json").read_text())["mpc_planner"]["risk_threshold"] == 0.2


def test_demo_passes_the_ensemble_config(tmp_path):
    world = save(tmp_path / "cal.pt", 2, collision_a=2.0, collision_b=-1.0, risk_threshold=0.4)
    config = tmp_path / "ensemble.json"
    config.write_text(json.dumps({"members": ["a", "b"], "risk_threshold": 0.2}))
    done = subprocess.run([sys.executable, "-m", "dreamnav", "demo", "--controller", "mpc", "--world", str(world),
                           "--ensemble-config", str(config), "--output", str(tmp_path / "demo")],
                          capture_output=True, text=True)
    assert done.returncode == 2 and "ensemble-config" in done.stderr       # refused before any flight
```

### Acceptance

1. `tests/test_ensemble.py` passes; `tests/test_learning.py` and `tests/test_evaluate_logging.py` pass
   unedited; full suite passes.
2. **G2**: the T0 `evaluate` commands of stage D rerun into `/tmp` for both scenarios;
   `compare_nav_episodes.py $G/nav-$s-a/episodes.csv <new>/episodes.csv` exits 0 for both (the challenge
   golden holds a hover fallback). The new challenge file's `fallbacks_risk + fallbacks_no_valid +
   fallbacks_non_finite` equals `fallbacks` in every row.
3. **Latency** (live, recorded in `results.md`): one `mpc` episode per scenario with
   `--world runs/world-matrix/mixed/seed{0,1,2}/world.pt --uncalibrated`, `--split train --layout-offset
   900500`, and the same with one checkpoint. `latency_p95_ms` for 3 members must be under 100 (review
   A's reference measured 61–62 ms p95 for three members and 18 ms for one). If it is not, stop:
   vectorising the member loop needs a plan addendum (spec §7).
4. Known-bads: validity from member 0 only; validity as OR; hover rule on member 0's risk; hover rule on
   the max over members; score = member 0's; members sharing one hidden state; members rolled out on
   member 0's predictions; disagreement with `unbiased=True`;
   disagreement over all 44 channels; calibration applied after the member mean with member 0's pair;
   checkpoint `risk_threshold` used under `--uncalibrated`;
   `MPCConfig` threshold used for a calibrated single checkpoint; `ensemble_config` threshold used with
   one member; reasons swapped; a reason counter not reset; `fallbacks` no longer the sum; goal change
   resetting member 0 only; generator reseeded per member (breaks rule 5 for two identical members);
   reason columns swapped or hard-wired to 0 in `episodes.csv`; `evaluate` or the CLI dropping
   `ensemble_config`; `demo` dropping the new arguments.

Commits: `Add failing ensemble planner tests`, `Add ensemble planner, threshold precedence and fallback reasons`.

## T3 — Early stopping and the lead-time head (W5, W5-L)

Files (Qwen): `dreamnav/data.py` (`lead_labels`, `EpisodeWindows`), `dreamnav/model.py` (`GRUWorldModel`,
`load_world_model`), `dreamnav/train.py` (`batch_loss`, `train_world`), `dreamnav/cli.py`.
Tests (Claude): `tests/test_lead_training.py` (new).

### Interfaces

```python
def lead_labels(collisions, steps)                               # data.py -> bool array, same length
class EpisodeWindows(Dataset):
    def __init__(self, episodes, length=32, lead_steps=None)
class GRUWorldModel(nn.Module):
    def __init__(self, mean=None, std=None, lead_steps=None)     # attribute lead_steps
    def forward(self, observations, actions, hidden=None, return_lead=False)
    def step(self, observation, action, hidden=None, return_lead=False)
def batch_loss(model, batch, positive_weight, rollout_steps=0, lead_weight=None, return_parts=False)
def train_world(data_dir, output, epochs=30, batch_size=64, length=32, seed=0, device="cpu",
                rollout_steps=5, train_transitions=None, val_data=None, patience=None, lead_steps=None)
```

1. `lead_labels`: for every flagged step `T`, steps `max(0, T − steps + 1) … T` are true; all else false.
2. `EpisodeWindows(..., lead_steps=k)`: every item gains `"lead"` (float32, padded like `collisions`),
   sliced from `lead_labels(episode["collisions"], k)` computed on the **whole episode** before
   windowing, so labels cross goal switches. With `lead_steps=None` items have exactly today's keys.
3. `GRUWorldModel`: `self.lead_steps = lead_steps`. When it is not `None`, `self.lead = nn.Linear(128, 1)`
   with bias −3 is created **after** every existing line of `__init__`, so the shared layers draw the
   same initial values as a default model under the same seed. A default model has no `lead` attribute
   and today's `state_dict` keys. `return_lead=True` returns the 4-tuple `(prediction, collision, hidden,
   lead_logits)` (`lead_logits` shaped like `collision`); on a model without the head it raises
   `ValueError` containing `lead head`. `return_lead=False` returns today's 3-tuple.
   `load_world_model` builds `GRUWorldModel(lead_steps=checkpoint.get("lead_steps"))`.
4. `batch_loss(..., lead_weight=None)` is today's function, call for call. With a tensor `lead_weight`
   the first forward pass uses `return_lead=True` and the loss gains `0.2 ×` the masked mean of
   `binary_cross_entropy_with_logits(lead_logits, batch["lead"], pos_weight=lead_weight)`, normalised as
   the collision term is. `return_parts=True` returns the 3-tuple `(total, base, lead)` of scalar
   tensors: `total` is the value returned otherwise, `lead` is the term just described (the `0.2 ×`
   included; a zero scalar when `lead_weight is None`) and `base = total − lead`, the loss a model
   without the head would be given. `return_parts=False` returns `total` alone, as today.
5. `train_world(..., lead_steps=k)`: `ValueError` unless `k >= 1`. Both loaders and the per-source
   validation loaders use `EpisodeWindows(..., lead_steps=k)`; the model is `GRUWorldModel(mean, std, k)`;
   lead positives = sum over training episodes of `lead_labels(...).sum()`; lead weight by the same
   clamp formula as line 150: lead weight = `min(20, max(1, (total − lead positives) / max(1, lead
   positives)))`; every `batch_loss` call (training, validation, per-source validation) gets it. The checkpoint gains `"lead_steps": k`
   (int); the result and `training.json` gain `lead_steps`, `lead_positive_transitions` (int) and
   `lead_positive_weight` (float). With `lead_steps=None` none of these keys exist.

   **The two parts are logged separately** (approval condition). With `lead_steps` given, every
   `batch_loss` call passes `return_parts=True` by keyword; the optimiser, the non-finite check,
   `train_loss`, `val_loss`, `val_loss_by_source`, the best epoch and `--patience` all use `total`, as
   above. Every `history` row gains `train_base_loss`, `train_lead_loss`, `val_base_loss` and
   `val_lead_loss`: the means over the epoch's batches of `base` and of `lead`, taken exactly as
   `train_loss` and `val_loss` are taken of `total`. The result and `training.json` gain
   `best_val_base_loss` and `best_val_lead_loss`: the two values of the row whose checkpoint was saved
   (the best epoch, not the last one). With `lead_steps=None` no call passes `return_parts`, rows have
   today's keys and neither `best_val_*_loss` key exists.
   The total is a within-run quantity only: it picks that run's best epoch and stops it. **Nothing
   compares the total of one run with the loss of a run from another arm or config**; T7's table shows
   `best_val_base_loss` for an arm and never ranks on a loss, and T10 step 3 and T11 quote the base loss.
6. `train_world(..., patience=n)`: `ValueError` unless `n >= 1`. An epoch whose `val_loss` is not
   strictly below the best so far is stale; `n` consecutive stale epochs end training after that epoch.
   The result and `training.json` gain `patience`, `best_epoch` (the saved checkpoint's epoch) and
   `stopped_epoch` (the last epoch run, `stopped_epoch = len(history)`) — only when `patience` is given.
7. With both `None`: G3 bit for bit.
8. CLI `train-world`: `--patience` and `--lead-steps` (`type=int`, default `None`), passed by keyword.

### Tests (literal; Claude commits these red)

`tests/test_lead_training.py`:

```python
import inspect
import json
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dreamnav.config import EnvConfig
from dreamnav.data import EpisodeWindows, lead_labels, read_episodes
from dreamnav.model import GRUWorldModel, load_world_model
import dreamnav.train as train_module
from dreamnav.train import batch_loss, train_world

SMALL = dict(epochs=1, batch_size=4, length=8)


def write_split(root, split, lengths, first_id=0, collide=False):
    directory = root / split
    directory.mkdir(parents=True)
    rng = np.random.default_rng(first_id)
    for index, length in enumerate(lengths):
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        collisions = np.zeros(length, dtype=bool)
        collisions[-1] = collide
        np.savez(directory / f"episode-{index:06d}.npz", observations=obs[:-1], next_observations=obs[1:],
                 actions=rng.uniform(-1, 1, (length, 4)).astype(np.float32), collisions=collisions,
                 goal_changed=np.zeros(length, dtype=bool), terminated=ended, truncated=np.zeros(length, dtype=bool),
                 sensor_validity=np.ones((length, 32), dtype=bool), layout_id=np.array(first_id + index))
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig())}))


def dataset(root, collide=True):
    write_split(root, "train", (30, 30, 30, 30), 0, collide)
    write_split(root, "val", (30, 30), 1_000_000, collide)
    return root


def episode():
    n = 12                                                           # goal switch at 5, crash at 11
    obs = np.random.default_rng(0).normal(size=(n, 44)).astype(np.float32)
    collisions = np.zeros(n, dtype=bool)
    collisions[-1] = True
    return {"observations": obs, "actions": np.zeros((n, 4), dtype=np.float32), "next_observations": obs + .01,
            "collisions": collisions, "goal_changed": np.array([False] * 5 + [True] + [False] * 6),
            "terminated": np.array([False] * 11 + [True]), "truncated": np.zeros(n, dtype=bool),
            "sensor_validity": np.ones((n, 32), dtype=bool)}


def flags(*indices, n=8):
    out = np.zeros(n, dtype=bool)
    out[list(indices)] = True
    return out


def test_lead_labels_literal():
    assert lead_labels(flags(6), 3).tolist() == [False, False, False, False, True, True, True, False]
    assert lead_labels(flags(6), 1).tolist() == flags(6).tolist()
    assert lead_labels(flags(6), 10).tolist() == [True] * 7 + [False]
    assert lead_labels(flags(1), 5).tolist() == [True, True] + [False] * 6
    assert lead_labels(flags(), 5).tolist() == [False] * 8
    assert lead_labels(flags(1, 7), 2).tolist() == [True, True, False, False, False, False, True, True]
    assert lead_labels(flags(6), 3).dtype == bool


def test_windows_carry_labels_computed_on_the_whole_episode():
    windows = EpisodeWindows([episode()], 8, lead_steps=8)           # labels true for steps 4..11
    assert [w["mask"].sum().item() for w in windows] == [6, 2, 6, 2]
    assert windows[0]["lead"].tolist() == [0, 0, 0, 0, 1, 1, 0, 0]   # positives before the goal switch; padded
    assert windows[2]["lead"].tolist() == [1, 1, 1, 1, 1, 1, 0, 0]
    assert windows[0]["lead"].dtype == torch.float32
    assert windows[0]["collisions"].sum() == 0 and windows[2]["collisions"].sum() == 1
    plain = EpisodeWindows([episode()], 8)[0]
    assert set(plain) == {"observations", "actions", "next_observations", "collisions", "sensor_validity", "mask"}
    assert set(windows[0]) == set(plain) | {"lead"}


def test_lead_head_leaves_the_default_model_unchanged():
    torch.manual_seed(3)
    plain = GRUWorldModel()
    torch.manual_seed(3)
    lead = GRUWorldModel(lead_steps=5)
    keys = set(plain.state_dict())
    assert keys == {"mean", "std", "encoder.0.weight", "encoder.0.bias", "encoder.2.weight", "encoder.2.bias",
                    "gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0", "delta.weight",
                    "delta.bias", "collision.weight", "collision.bias"}
    assert set(lead.state_dict()) == keys | {"lead.weight", "lead.bias"}
    assert all(torch.equal(plain.state_dict()[key], lead.state_dict()[key]) for key in keys)
    assert lead.lead.bias.item() == -3 and lead.lead_steps == 5 and plain.lead_steps is None
    assert not hasattr(plain, "lead")
    obs, actions = torch.randn(2, 6, 44), torch.randn(2, 6, 4)
    prediction, collision, hidden, lead_logits = lead(obs, actions, return_lead=True)
    assert lead_logits.shape == collision.shape == (2, 6)
    assert not torch.equal(lead_logits, collision)
    three = lead(obs, actions)
    assert len(three) == 3 and torch.equal(three[0], prediction) and torch.equal(three[1], collision)
    step = lead.step(obs[:, 0], actions[:, 0], None, return_lead=True)
    assert len(step) == 4 and step[3].shape == (2,)
    torch.testing.assert_close(step[3], lead_logits[:, 0])
    assert len(lead.step(obs[:, 0], actions[:, 0])) == 3
    with pytest.raises(ValueError, match="lead head"):
        plain(obs, actions, return_lead=True)


def test_lead_term_of_the_loss():
    torch.manual_seed(2)
    model = GRUWorldModel(lead_steps=3)
    sample = {k: v[None] for k, v in EpisodeWindows([episode()], 8, lead_steps=3)[2].items()}
    assert sample["lead"].sum() == 3 and sample["mask"].sum() == 6
    plain = batch_loss(model, sample, torch.tensor(1.), 5)
    with_lead = batch_loss(model, sample, torch.tensor(1.), 5, lead_weight=torch.tensor(4.))
    lead_logits = model(sample["observations"], sample["actions"], return_lead=True)[3]
    bce = F.binary_cross_entropy_with_logits(lead_logits, sample["lead"], reduction="none", pos_weight=torch.tensor(4.))
    expected = 0.2 * (bce * sample["mask"]).sum() / sample["mask"].sum()
    assert expected > 0.05
    torch.testing.assert_close(with_lead - plain, expected, rtol=0, atol=1e-6)
    changed = {k: v.clone() for k, v in sample.items()}
    changed["lead"][:, 6:] = 1                                       # padding does not count
    torch.testing.assert_close(with_lead, batch_loss(model, changed, torch.tensor(1.), 5, lead_weight=torch.tensor(4.)))
    torch.testing.assert_close(plain, batch_loss(GRUWorldModel_like(model), sample, torch.tensor(1.), 5))
    total, base, lead = batch_loss(model, sample, torch.tensor(1.), 5, lead_weight=torch.tensor(4.), return_parts=True)
    torch.testing.assert_close(total, with_lead, rtol=0, atol=1e-7)
    torch.testing.assert_close(lead, expected, rtol=0, atol=1e-6)    # the term as it enters the total, 0.2 included
    torch.testing.assert_close(base, plain, rtol=0, atol=1e-5)
    assert total.shape == base.shape == lead.shape == ()
    total, base, lead = batch_loss(model, sample, torch.tensor(1.), 5, return_parts=True)
    assert lead.item() == 0.0
    torch.testing.assert_close(total, plain, rtol=0, atol=1e-7)
    torch.testing.assert_close(base, plain, rtol=0, atol=1e-7)


def GRUWorldModel_like(model):
    """A default model with the same shared weights: its loss is the lead model's loss without the term."""
    plain = GRUWorldModel()
    plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("lead.")})
    return plain


def test_training_with_a_lead_head(tmp_path):
    data = dataset(tmp_path / "a")
    result = train_world(data, tmp_path / "out", lead_steps=3, **SMALL)
    assert result["lead_steps"] == 3 and result["lead_positive_transitions"] == 12   # 4 episodes x 3 steps
    assert type(result["lead_positive_transitions"]) is int
    assert result["lead_positive_weight"] == 9.0                     # (120 - 12) / 12
    assert result["collision_positive_transitions"] == 4 and result["positive_weight"] == 20.0
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert [saved[k] for k in ("lead_steps", "lead_positive_transitions", "lead_positive_weight")] == [3, 12, 9.0]
    model, checkpoint = load_world_model(tmp_path / "out/world.pt")
    assert checkpoint["lead_steps"] == 3 and type(checkpoint["lead_steps"]) is int and model.lead_steps == 3
    loader = DataLoader(EpisodeWindows(read_episodes(data / "val"), 8, lead_steps=3), batch_size=4)
    with torch.inference_mode():
        expected = np.mean([batch_loss(model, batch, torch.tensor(20.), 5, lead_weight=torch.tensor(9.)).item()
                            for batch in loader])
        without = np.mean([batch_loss(model, batch, torch.tensor(20.), 5).item() for batch in loader])
    assert result["history"][0]["val_loss"] == pytest.approx(expected, abs=1e-6)
    assert expected - without > 0.01                                 # the lead term is in the validation loss
    row = result["history"][0]
    assert set(row) == {"epoch", "train_loss", "val_loss", "train_base_loss", "train_lead_loss", "val_base_loss",
                        "val_lead_loss"}
    assert row["val_base_loss"] == pytest.approx(without, abs=1e-5)  # the two parts are logged separately
    assert row["val_lead_loss"] == pytest.approx(expected - without, abs=1e-5)
    assert row["val_base_loss"] + row["val_lead_loss"] == pytest.approx(row["val_loss"], abs=1e-5)
    assert row["train_lead_loss"] > 0.01 and row["train_base_loss"] > 0.01
    assert row["train_base_loss"] + row["train_lead_loss"] == pytest.approx(row["train_loss"], abs=1e-5)
    assert result["best_val_loss"] == row["val_loss"]
    assert result["best_val_base_loss"] == row["val_base_loss"] and result["best_val_lead_loss"] == row["val_lead_loss"]
    assert [saved[k] for k in ("best_val_base_loss", "best_val_lead_loss")] == [row["val_base_loss"], row["val_lead_loss"]]
    assert saved["history"][0] == row
    plain = train_world(data, tmp_path / "plain", **SMALL)
    assert not {"lead_steps", "lead_positive_transitions", "lead_positive_weight", "patience", "best_epoch",
                "stopped_epoch", "best_val_base_loss", "best_val_lead_loss"} & set(plain)
    assert set(plain["history"][0]) == {"epoch", "train_loss", "val_loss"}
    plain_model, plain_checkpoint = load_world_model(tmp_path / "plain/world.pt")
    assert "lead_steps" not in plain_checkpoint and plain_model.lead_steps is None
    for bad in (0, -1):
        with pytest.raises(ValueError):
            train_world(data, tmp_path / "bad", lead_steps=bad, **SMALL)


SCRIPTS = [([5, 4, 4.5, 4.2, 4.1, 3], 2, 6, 4, 2), ([5, 4, 4.5, 4.2, 4.1, 3], 3, 6, 5, 2),
           ([5, 4, 4.5, 4.2, 4.1, 3], 4, 6, 6, 6), ([5, 5, 5, 1], 2, 4, 3, 1), ([5, 4, 3], 1, 3, 3, 3),
           ([5, 6, 4, 6, 6, 1], 2, 6, 5, 3)]


@pytest.mark.parametrize("script, patience, cap, stopped, best", SCRIPTS)
def test_patience_counts_consecutive_epochs_without_strict_improvement(tmp_path, monkeypatch, script, patience,
                                                                       cap, stopped, best):
    data = dataset(tmp_path / "a", collide=False)
    batches = len(DataLoader(EpisodeWindows(read_episodes(data / "val"), 8), batch_size=4))
    real, calls = train_module.batch_loss, []

    # The fake's call count assumes one validation directory (per-source loaders exist only with several).
    def fake(model, batch, *args, **kwargs):
        if model.training:
            return real(model, batch, *args, **kwargs)
        calls.append(1)
        return torch.tensor(float(script[(len(calls) - 1) // batches]), dtype=torch.float64)

    monkeypatch.setattr(train_module, "batch_loss", fake)
    result = train_world(data, tmp_path / "out", epochs=cap, batch_size=4, length=8, patience=patience)
    assert [row["val_loss"] for row in result["history"]] == [float(v) for v in script[:stopped]]
    assert [result[k] for k in ("patience", "stopped_epoch", "best_epoch")] == [patience, stopped, best]
    assert result["best_val_loss"] == float(script[best - 1])
    assert torch.load(tmp_path / "out/world.pt", weights_only=True)["epoch"] == best
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert [saved[k] for k in ("patience", "stopped_epoch", "best_epoch")] == [patience, stopped, best]


def test_no_patience_runs_every_epoch_and_bad_values_are_refused(tmp_path, monkeypatch):
    data = dataset(tmp_path / "a", collide=False)
    result = train_world(data, tmp_path / "out", epochs=3, batch_size=4, length=8)
    assert len(result["history"]) == 3 and "patience" not in result and "stopped_epoch" not in result
    for bad in (0, -2):
        with pytest.raises(ValueError):
            train_world(data, tmp_path / "bad", patience=bad, **SMALL)


def test_cli_patience_and_lead_steps(tmp_path):
    data = dataset(tmp_path / "a")
    done = subprocess.run([sys.executable, "-m", "dreamnav", "train-world", "--data", str(data), "--epochs", "2",
                           "--batch-size", "4", "--sequence-length", "8", "--patience", "1", "--lead-steps", "3",
                           "--output", str(tmp_path / "out")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert saved["patience"] == 1 and saved["lead_steps"] == 3 and saved["stopped_epoch"] in (1, 2)


def test_every_loss_call_has_the_lead_term_and_per_source_validation_too(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, first in ((a, 0), (b, 100)):
        write_split(root, "train", (30, 30, 30, 30), first, True)
        write_split(root, "val", (30, 30), 1_000_000 + first, True)
    real, seen = train_module.batch_loss, []

    def spy(model, batch, *args, **kwargs):
        bound = inspect.signature(real).bind(model, batch, *args, **kwargs).arguments
        seen.append((model.training, "lead" in batch, bound.get("lead_weight"), kwargs.get("return_parts")))
        return real(model, batch, *args, **kwargs)

    monkeypatch.setattr(train_module, "batch_loss", spy)
    result = train_world([a, b], tmp_path / "out", lead_steps=3, **SMALL)
    monkeypatch.undo()
    assert result["lead_positive_weight"] == 9.0
    assert {training for training, _, _, _ in seen} == {True, False}    # the training loss carries the term too
    assert all(has and weight is not None and float(weight) == 9.0 and parts is True for _, has, weight, parts in seen)
    model, _ = load_world_model(tmp_path / "out/world.pt")
    by_source = result["history"][0]["val_loss_by_source"]
    for directory in (a, b):
        loader = DataLoader(EpisodeWindows(read_episodes(directory / "val"), 8, lead_steps=3), batch_size=4)
        with torch.inference_mode():
            expected = np.mean([batch_loss(model, batch, torch.tensor(result["positive_weight"]), 5,
                                           lead_weight=torch.tensor(9.)).item() for batch in loader])
            without = np.mean([batch_loss(model, batch, torch.tensor(result["positive_weight"]), 5).item() for batch in loader])
        assert by_source[str(directory)] == pytest.approx(expected, abs=1e-6) and expected - without > 0.01


def test_lead_positive_weight_is_clamped(tmp_path):
    data = dataset(tmp_path / "a")
    assert train_world(data, tmp_path / "one", lead_steps=1, **SMALL)["lead_positive_weight"] == 20.0    # 116 / 4 = 29
    assert train_world(data, tmp_path / "all", lead_steps=30, **SMALL)["lead_positive_weight"] == 1.0    # 0 / 120
    none = train_world(dataset(tmp_path / "b", collide=False), tmp_path / "none", lead_steps=3, **SMALL)
    assert none["lead_positive_transitions"] == 0 and none["lead_positive_weight"] == 20.0


PARTS = [(5.0, 4.0, 1.0), (3.0, 2.75, 0.25), (4.0, 1.0, 3.0)]        # (total, base, lead) per epoch; the base is lowest in epoch 3


def test_the_best_epoch_is_chosen_on_the_total_and_its_two_parts_are_recorded(tmp_path, monkeypatch):
    data = dataset(tmp_path / "a")
    batches = len(DataLoader(EpisodeWindows(read_episodes(data / "val"), 8, lead_steps=3), batch_size=4))
    real, calls = train_module.batch_loss, []

    def fake(model, batch, *args, **kwargs):
        if model.training:
            return real(model, batch, *args, **kwargs)
        assert kwargs.get("return_parts") is True
        calls.append(1)
        return tuple(torch.tensor(value, dtype=torch.float64) for value in PARTS[(len(calls) - 1) // batches])

    monkeypatch.setattr(train_module, "batch_loss", fake)
    result = train_world(data, tmp_path / "out", epochs=3, batch_size=4, length=8, lead_steps=3, patience=5)
    assert [(row["val_loss"], row["val_base_loss"], row["val_lead_loss"]) for row in result["history"]] == PARTS
    assert result["best_epoch"] == 2 and result["best_val_loss"] == 3.0      # within the run, the total decides
    assert result["best_val_base_loss"] == 2.75 and result["best_val_lead_loss"] == 0.25
    saved = json.loads((tmp_path / "out/training.json").read_text())
    assert [saved[k] for k in ("best_val_loss", "best_val_base_loss", "best_val_lead_loss")] == [3.0, 2.75, 0.25]
    assert torch.load(tmp_path / "out/world.pt", weights_only=True)["epoch"] == 2
```

### Acceptance

1. `tests/test_lead_training.py` passes; `tests/test_learning.py`, `tests/test_train_sources.py`,
   `tests/test_world_matrix.py` pass unedited; full suite passes.
2. **G3**, both halves: the T0 `train-world` command rerun, `compare_training.py $G/train-mixed-2ep-a <new>`
   exits 0; `eval-world` rerun, `compare_forecast.py` exits 0. `runs/world-matrix/mixed/seed0/world.pt`
   loads through `load_world_model` (strict).
3. Known-bads: lead labels computed per window after slicing; labels `T − k … T` (k + 1 steps); labels
   `T − k + 1 … T − 1` (crash step dropped); lead head created before `self.collision`; lead bias 0;
   lead loss without the mask; lead loss with the one-step `pos_weight`; lead weight 1.0 instead of 0.2;
   validation loaders without `lead_steps`; `lead_steps` missing from the checkpoint; `load_world_model`
   ignoring it; patience counting non-consecutive stale epochs; `<=` as improvement; stopping one epoch
   early or late; `best_epoch` = `stopped_epoch`; patience keys written without `--patience`;
   `lead_positive_weight` from collision positives; training loss without the lead term; lead weight
   without the clamp; only the total logged (no `*_base_loss` / `*_lead_loss`); `val_base_loss` holding
   the total; `lead` part without the 0.2; `best_val_base_loss` taken from the last epoch; the best
   epoch chosen on the base loss; the part keys written for a model without the head.

Commits: `Add failing early stopping and lead head tests`, `Add early stopping and the lead-time head`.

## T4 — `eval-world`: ECE, reliability, calibrated metrics (W1, W3)

Files (Qwen): `dreamnav/evaluate.py` (`evaluate_world` and two new functions), `dreamnav/cli.py`.
Tests (Claude): `tests/test_eval_world.py` (new).

### Interfaces

```python
def ece(probs, labels, bins=10)                                   # -> float
def reliability(probs, labels, bins=10)                           # -> list of `bins` dicts
def evaluate_world(checkpoint, data_dir, output, split="test", max_windows=256)
```

1. Bin index of a probability: `min(int(p * bins), bins − 1)`. `ece` = sum over non-empty bins of
   `(count / N) · |mean probability − positive fraction|`. `reliability` returns, per bin in order,
   `{"bin": i, "count": int, "mean_probability": float or None, "positive_fraction": float or None}`
   (`None` for an empty bin).
2. `data_dir` is a path or a list of paths. For each, the manifest is validated as today; episodes are
   concatenated in order; the two overlap checks run on the union. `forecast.json` gains `"data":
   [str(d), ...]`. One directory gives exactly today's windows and numbers.
3. `max_windows == 0` uses every candidate window (in the permutation's order); a negative value raises
   the existing `ValueError`, whose message is reworded from "max_windows must be positive" to
   "max_windows must be zero or positive" (it still contains `max_windows`, which the test matches).
4. `(a, b, risk_threshold) = checkpoint_calibration(metadata)`. Every key that exists today keeps its uncalibrated
   value, computed through `collision_probability(logits)` (both sigmoid sites). Added:
   - per horizon: `collision_precision_at_0.5`, `calibrated_collision_brier_score`,
     `calibrated_collision_recall_at_0.5`, `calibrated_collision_precision_at_0.5` (recall `None`
     without positives, precision `None` without predicted positives; "predicted positive" is `>= 0.5`);
   - in `one_step_collision_all_transitions`: `ece`;
   - top-level `calibrated`: `{"present": "collision_a" in metadata, "collision_a": a, "collision_b": b,
     "one_step_collision_all_transitions": {"brier_score", "recall_at_0.5", "precision_at_0.5", "ece",
     "base_rate_brier_score", "recall_at_risk_threshold", "precision_at_risk_threshold"},
     "risk_threshold": risk_threshold as a float, or None}` from `collision_probability(logits, a, b)`;
     always written. The two `*_at_risk_threshold` values are recall and precision of the calibrated
     probabilities at the checkpoint's own remapped threshold (`risk_threshold`, the image of 0.85 that
     `calibrate` stored: the value the planner hovers on), with "predicted positive" = **strictly
     above** the threshold, as `planner.py` compares; recall is `None` without positives, precision
     `None` without predicted positives, and both are `None` when the checkpoint has no
     `risk_threshold`. They are added to this calibrated block only (approval: after calibration the
     recall is read at the remapped threshold; a lower recall at 0.5 is expected when the map lowers
     every probability, and is not a finding);
   - top-level `reliability`: `{"uncalibrated": reliability(...), "calibrated": reliability(...)}` over
     all transitions.
5. `reliability.png` is written next to `forecast.png`: two panels (uncalibrated, calibrated), mean
   probability against positive fraction per non-empty bin, with the diagonal.
6. CLI `eval-world`: `--data` becomes `nargs="+"` (default `["data/flights"]`); `--max-windows 0` is accepted.

### Tests (literal; Claude commits these red)

`tests/test_eval_world.py`:

```python
import json
import shutil
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch

from dreamnav.calibrate import one_step_logits
from dreamnav.config import EnvConfig
from dreamnav.data import read_episodes
from dreamnav.evaluate import ece, evaluate_world, reliability
from dreamnav.model import GRUWorldModel, load_world_model

OLD_HORIZON = {"samples", "collision_positives", "collision_brier_score", "collision_recall_at_0.5",
               "state_normalized_rmse", "lidar_rmse", "persistence_state_normalized_rmse", "persistence_lidar_rmse",
               "velocity_rmse", "persistence_velocity_rmse", "attitude_rmse", "persistence_attitude_rmse",
               "goal_offset_rmse", "persistence_goal_offset_rmse"}
OLD_ONE_STEP = {"transitions", "positive_transitions", "brier_score", "recall_at_0.5", "precision_at_0.5",
                "base_rate_brier_score"}
FLAGS = {0: [0, 9, 24, 39]}                                          # h1 and h10 of window 0, h5 and h20 of window 20


def write_data(root, lengths=(45, 7), flags=FLAGS, first_id=2_000_000, split="test"):
    directory = root / split
    directory.mkdir(parents=True)
    rng = np.random.default_rng(first_id)
    for index, length in enumerate(lengths):
        obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
        collisions = np.zeros(length, dtype=bool)
        collisions[flags.get(index, [])] = True
        ended = np.zeros(length, dtype=bool)
        ended[-1] = True
        np.savez(directory / f"episode-{index:06d}.npz", observations=obs[:-1], next_observations=obs[1:],
                 actions=rng.uniform(-1, 1, (length, 4)).astype(np.float32), collisions=collisions,
                 goal_changed=np.zeros(length, dtype=bool), terminated=ended, truncated=np.zeros(length, dtype=bool),
                 sensor_validity=np.ones((length, 32), dtype=bool), layout_id=np.array(first_id + index))
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig())}))
    return root


def save_world(path, **extra):
    torch.manual_seed(0)
    model = GRUWorldModel()
    with torch.no_grad():
        model.collision.weight.mul_(8)
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0],
                "val_layout_ids": [1_000_000]} | extra, path)
    return path


def forecast(world, data, output, **arguments):
    evaluate_world(world, data, output, **arguments)
    return json.loads((output / "forecast.json").read_text())


def test_ece_and_reliability_literal():
    assert ece(np.array([.05, .05, .95, .95]), np.array([0, 0, 1, 0])) == pytest.approx(0.25)
    assert ece(np.array([1.0, 1.0]), np.array([1, 1])) == 0.0        # p = 1 falls in the last bin
    assert ece(np.array([.05, .05, .05, .95]), np.array([0, 0, 0, 0])) == pytest.approx(0.275)
    assert ece(np.array([1.0, 1.0]), np.array([0, 0])) == pytest.approx(1.0)
    assert ece(np.array([0.1]), np.array([1])) == pytest.approx(0.9)
    assert ece(np.array([.2, .4]), np.array([1, 0]), bins=2) == pytest.approx(0.2)   # one bin: |.3 - .5|
    assert type(ece(np.array([.5]), np.array([True]))) is float
    table = reliability(np.array([.05, .05, .95, 1.0]), np.array([0, 0, 1, 0]))
    assert len(table) == 10 and [row["bin"] for row in table] == list(range(10))
    assert [row["count"] for row in table] == [2, 0, 0, 0, 0, 0, 0, 0, 0, 2]
    assert table[0] == {"bin": 0, "count": 2, "mean_probability": pytest.approx(.05), "positive_fraction": 0.0}
    assert table[9]["mean_probability"] == pytest.approx(.975) and table[9]["positive_fraction"] == 0.5
    assert table[4] == {"bin": 4, "count": 0, "mean_probability": None, "positive_fraction": None}


def test_old_keys_keep_their_values_and_the_calibrated_block_is_always_there(tmp_path):
    data = write_data(tmp_path / "data")
    plain = forecast(save_world(tmp_path / "plain.pt"), data, tmp_path / "plain", max_windows=0)
    shifted = forecast(save_world(tmp_path / "up.pt", collision_a=1.0, collision_b=20.0), data, tmp_path / "up",
                       max_windows=0)
    assert plain["windows"] == shifted["windows"] == 2 and plain["data"] == [str(data)]
    assert set(plain["horizons"]) == {"1", "5", "10", "20"}
    for horizon in plain["horizons"]:
        old, new = plain["horizons"][horizon], shifted["horizons"][horizon]
        assert set(old) == OLD_HORIZON | {"collision_precision_at_0.5", "calibrated_collision_brier_score",
                                          "calibrated_collision_recall_at_0.5", "calibrated_collision_precision_at_0.5"}
        assert {key: old[key] for key in OLD_HORIZON} == {key: new[key] for key in OLD_HORIZON}
        assert old["samples"] == 2 and old["collision_positives"] == 1
        assert old["calibrated_collision_brier_score"] == old["collision_brier_score"]       # identity
        assert old["calibrated_collision_recall_at_0.5"] == old["collision_recall_at_0.5"]
        assert old["calibrated_collision_precision_at_0.5"] == old["collision_precision_at_0.5"]
        assert new["calibrated_collision_brier_score"] == pytest.approx(0.5, abs=1e-4)       # p = 1 everywhere
        assert new["calibrated_collision_recall_at_0.5"] == 1.0
        assert new["calibrated_collision_precision_at_0.5"] == 0.5
    block, same = plain["one_step_collision_all_transitions"], shifted["one_step_collision_all_transitions"]
    assert set(block) == OLD_ONE_STEP | {"ece"} and block == same
    assert block["transitions"] == 52 and block["positive_transitions"] == 4
    model, _ = load_world_model(tmp_path / "plain.pt")
    logits, labels = one_step_logits(model, read_episodes(data / "test"))
    probs = torch.sigmoid(logits).numpy().astype(float)
    assert block["ece"] == pytest.approx(ece(probs, labels), abs=1e-6)
    assert block["brier_score"] == pytest.approx(float(np.mean((probs - labels) ** 2)), abs=1e-6)
    identity = plain["calibrated"]
    assert set(identity) == {"present", "collision_a", "collision_b", "risk_threshold", "one_step_collision_all_transitions"}
    assert [identity[k] for k in ("present", "collision_a", "collision_b")] == [False, 1.0, 0.0]
    inner = identity["one_step_collision_all_transitions"]
    shared = {"brier_score", "recall_at_0.5", "precision_at_0.5", "ece", "base_rate_brier_score"}
    assert set(inner) == shared | {"recall_at_risk_threshold", "precision_at_risk_threshold"}
    assert {key: inner[key] for key in shared} == {key: block[key] for key in shared}
    up = shifted["calibrated"]
    assert [up[k] for k in ("present", "collision_a", "collision_b")] == [True, 1.0, 20.0]
    inner = up["one_step_collision_all_transitions"]
    assert inner["brier_score"] == pytest.approx(48 / 52, abs=1e-4) and inner["ece"] == pytest.approx(48 / 52, abs=1e-4)
    assert inner["recall_at_0.5"] == 1.0 and inner["precision_at_0.5"] == pytest.approx(4 / 52)
    assert inner["base_rate_brier_score"] == block["base_rate_brier_score"]
    for name in ("uncalibrated", "calibrated"):
        assert sum(row["count"] for row in shifted["reliability"][name]) == 52
    assert shifted["reliability"]["calibrated"][9]["count"] == 52
    assert shifted["reliability"]["uncalibrated"] == plain["reliability"]["uncalibrated"]
    assert (tmp_path / "up/reliability.png").stat().st_size > 0 and (tmp_path / "up/forecast.png").exists()


def test_a_fitted_map_is_used_and_low_probabilities_give_no_predicted_positive(tmp_path):
    data = write_data(tmp_path / "data")
    down = forecast(save_world(tmp_path / "down.pt", collision_a=2.0, collision_b=-20.0), data, tmp_path / "down",
                    max_windows=0)
    for horizon in down["horizons"].values():
        assert horizon["calibrated_collision_brier_score"] == pytest.approx(0.5, abs=1e-4)   # one positive of two
        assert horizon["calibrated_collision_recall_at_0.5"] == 0.0
        assert horizon["calibrated_collision_precision_at_0.5"] is None
    inner = down["calibrated"]["one_step_collision_all_transitions"]
    assert inner["precision_at_0.5"] is None and inner["recall_at_0.5"] == 0.0
    fitted = forecast(save_world(tmp_path / "fit.pt", collision_a=2.0, collision_b=1.0), data, tmp_path / "fit")
    model, _ = load_world_model(tmp_path / "fit.pt")
    logits, labels = one_step_logits(model, read_episodes(data / "test"))
    probs = torch.sigmoid(2 * logits + 1).numpy().astype(float)
    inner = fitted["calibrated"]["one_step_collision_all_transitions"]
    assert inner["brier_score"] == pytest.approx(float(np.mean((probs - labels) ** 2)), abs=1e-6)
    assert inner["ece"] == pytest.approx(ece(probs, labels), abs=1e-6)


def test_several_directories_and_window_limits(tmp_path):
    first = write_data(tmp_path / "a")
    second = write_data(tmp_path / "b", lengths=(65,), flags={}, first_id=2_000_100)
    world = save_world(tmp_path / "world.pt")
    one = forecast(world, first, tmp_path / "one")
    as_list = forecast(world, [str(first)], tmp_path / "list")
    assert one == as_list
    both = forecast(world, [first, second], tmp_path / "both", max_windows=0)
    assert both["data"] == [str(first), str(second)] and both["windows"] == 5        # 2 + 3
    assert both["one_step_collision_all_transitions"]["transitions"] == 117
    assert forecast(world, [first, second], tmp_path / "cap", max_windows=4)["windows"] == 4
    assert forecast(world, [first, second], tmp_path / "default")["windows"] == 5
    with pytest.raises(ValueError, match="max_windows"):
        evaluate_world(world, first, tmp_path / "neg", max_windows=-1)
    overlapping = write_data(tmp_path / "c", first_id=0)
    with pytest.raises(ValueError, match="overlap"):
        evaluate_world(world, [first, overlapping], tmp_path / "overlap")
    other = write_data(tmp_path / "d", first_id=2_000_200)
    manifest = other / "test/manifest.json"
    manifest.write_text(json.dumps({"env_config": asdict(EnvConfig()) | {"lidar_range": 4.0}}))
    with pytest.raises(ValueError, match="mismatch"):
        evaluate_world(world, [first, other], tmp_path / "config")


def test_cli_eval_world_takes_several_directories(tmp_path):
    first = write_data(tmp_path / "a")
    second = write_data(tmp_path / "b", lengths=(65,), flags={}, first_id=2_000_100)
    world = save_world(tmp_path / "world.pt")
    done = subprocess.run([sys.executable, "-m", "dreamnav", "eval-world", "--world", str(world), "--data", str(first),
                           str(second), "--max-windows", "0", "--output", str(tmp_path / "out")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "out/forecast.json").read_text())["windows"] == 5


def test_exactly_half_is_a_predicted_positive(tmp_path):
    data = write_data(tmp_path / "data")
    torch.manual_seed(0)
    model = GRUWorldModel()
    with torch.no_grad():
        model.collision.weight.zero_()
        model.collision.bias.zero_()
    torch.save({"model": model.state_dict(), "env_config": asdict(EnvConfig()), "train_layout_ids": [0],
                "val_layout_ids": [1_000_000]}, tmp_path / "half.pt")
    half = forecast(tmp_path / "half.pt", data, tmp_path / "half", max_windows=0)
    for horizon in half["horizons"].values():
        assert horizon["collision_recall_at_0.5"] == 1.0 and horizon["collision_precision_at_0.5"] == 0.5
        assert horizon["calibrated_collision_recall_at_0.5"] == 1.0
        assert horizon["calibrated_collision_precision_at_0.5"] == 0.5
    block = half["one_step_collision_all_transitions"]
    assert block["recall_at_0.5"] == 1.0 and block["precision_at_0.5"] == pytest.approx(4 / 52)
    assert half["reliability"]["uncalibrated"][5]["count"] == 52


def test_per_horizon_calibrated_metrics_use_a(tmp_path):
    data = write_data(tmp_path / "data")
    flat = forecast(save_world(tmp_path / "flat.pt", collision_a=0.0, collision_b=0.0), data, tmp_path / "flat",
                    max_windows=0)                                             # p = 0.5 exactly, whatever the logit
    for horizon in flat["horizons"].values():
        assert horizon["calibrated_collision_brier_score"] == 0.25
        assert horizon["calibrated_collision_recall_at_0.5"] == 1.0
        assert horizon["calibrated_collision_precision_at_0.5"] == 0.5         # 0.5 counts as predicted positive
    inner = flat["calibrated"]["one_step_collision_all_transitions"]
    assert inner["brier_score"] == 0.25 and inner["precision_at_0.5"] == pytest.approx(4 / 52)


def test_uncalibrated_precision_ignores_the_map(tmp_path):
    data = write_data(tmp_path / "data")
    plain = forecast(save_world(tmp_path / "plain.pt"), data, tmp_path / "plain", max_windows=0)
    up = forecast(save_world(tmp_path / "up.pt", collision_a=1.0, collision_b=20.0), data, tmp_path / "up",
                  max_windows=0)
    for horizon in plain["horizons"]:
        assert up["horizons"][horizon]["collision_precision_at_0.5"] == plain["horizons"][horizon]["collision_precision_at_0.5"]


def test_two_directories_equal_one_merged_directory(tmp_path):
    first = write_data(tmp_path / "a")
    second = write_data(tmp_path / "b", lengths=(65, 50), flags={0: [3, 44], 1: [10]}, first_id=2_000_100)
    merged = tmp_path / "m"
    (merged / "test").mkdir(parents=True)
    shutil.copy(first / "test/manifest.json", merged / "test/manifest.json")
    files = sorted((first / "test").glob("episode-*.npz")) + sorted((second / "test").glob("episode-*.npz"))
    for index, path in enumerate(files):
        shutil.copy(path, merged / "test" / f"episode-{index:06d}.npz")
    world = save_world(tmp_path / "world.pt")
    for cap in (3, 0):
        one = forecast(world, merged, tmp_path / f"one{cap}", max_windows=cap)
        two = forecast(world, [first, second], tmp_path / f"two{cap}", max_windows=cap)
        assert one["windows"] == two["windows"] == (3 if cap else 7)
        assert {k: v for k, v in one.items() if k != "data"} == {k: v for k, v in two.items() if k != "data"}


def test_test_data_may_not_overlap_validation_layouts(tmp_path):
    first = write_data(tmp_path / "a")
    second = write_data(tmp_path / "v", first_id=1_000_000)
    with pytest.raises(ValueError, match="validation layouts"):
        evaluate_world(save_world(tmp_path / "world.pt"), [first, second], tmp_path / "out")


def test_recall_and_precision_at_the_remapped_threshold(tmp_path):
    data = write_data(tmp_path / "data")
    plain = forecast(save_world(tmp_path / "plain.pt"), data, tmp_path / "plain", max_windows=0)
    inner = plain["calibrated"]["one_step_collision_all_transitions"]
    assert plain["calibrated"]["risk_threshold"] is None             # no threshold in the checkpoint: nothing to report
    assert inner["recall_at_risk_threshold"] is None and inner["precision_at_risk_threshold"] is None
    model, _ = load_world_model(tmp_path / "plain.pt")
    logits, labels = one_step_logits(model, read_episodes(data / "test"))
    probs = torch.sigmoid(0.5 * logits.double() - 1.0).numpy()
    ordered = np.sort(probs[labels])
    threshold = float((ordered[1] + ordered[2]) / 2)                 # about 0.082: two of the four positives are above it
    assert int((probs > threshold).sum()) == 32 and np.abs(probs - threshold).min() > 1e-5
    mapped = forecast(save_world(tmp_path / "map.pt", collision_a=0.5, collision_b=-1.0, risk_threshold=threshold),
                      data, tmp_path / "map", max_windows=0)
    assert mapped["calibrated"]["risk_threshold"] == threshold
    inner = mapped["calibrated"]["one_step_collision_all_transitions"]
    assert inner["recall_at_risk_threshold"] == 0.5 and inner["precision_at_risk_threshold"] == pytest.approx(2 / 32)
    assert inner["recall_at_0.5"] == 0.0 and inner["precision_at_0.5"] is None    # the map lowers every probability
    assert "recall_at_risk_threshold" not in mapped["one_step_collision_all_transitions"]
    flat = forecast(save_world(tmp_path / "flat.pt", collision_a=0.0, collision_b=0.0, risk_threshold=0.5), data,
                    tmp_path / "flat", max_windows=0)["calibrated"]["one_step_collision_all_transitions"]
    assert flat["recall_at_risk_threshold"] == 0.0 and flat["precision_at_risk_threshold"] is None   # strictly above
    low = forecast(save_world(tmp_path / "low.pt", collision_a=0.0, collision_b=0.0, risk_threshold=0.25), data,
                   tmp_path / "low", max_windows=0)["calibrated"]["one_step_collision_all_transitions"]
    assert low["recall_at_risk_threshold"] == 1.0 and low["precision_at_risk_threshold"] == pytest.approx(4 / 52)
```

### Acceptance

1. `tests/test_eval_world.py` passes; `tests/test_learning.py` and `tests/test_world_matrix.py` pass
   unedited; full suite passes.
2. **G3** forecast half: `eval-world` rerun on `data/flights-local`, `compare_forecast.py
   $G/forecast-local/forecast.json <new>/forecast.json` exits 0 (new keys are allowed, every golden key
   keeps its value).
3. Known-bads: an existing key switched to the calibrated probability; calibrated metrics from identity
   when the keys are present; `ece` bin `int(p * 10)` without the clamp (index error at `p = 1`); `ece`
   unweighted mean over bins; bins by `round`; `max_windows=0` giving zero windows; windows sampled per
   directory; second directory's overlap or manifest not checked; `calibrated.present` always true;
   per-horizon precision with `> 0.5`; reliability computed on the sampled windows only; the
   `*_at_risk_threshold` keys missing; computed at 0.5; computed on the uncalibrated probabilities;
   `>=` at the risk threshold; written when the checkpoint has no `risk_threshold`.

Commits: `Add failing eval-world calibration tests`, `Add ECE, reliability and calibrated metrics to eval-world`.

## T5 — `scripts/lead_time.py` (criterion V-L)

Files (Qwen): `scripts/lead_time.py` (new). Tests (Claude): `tests/test_lead_time.py` (new).

### Interfaces

```python
def reference_windows(episode, lead, far=20)           # -> {"crash", "early", "no_crash": int arrays} or None
def model_scores(model, episode, references, lead)     # -> (max, last): float64 arrays, one entry per reference
def predicted_clearance(observation, validity, lead)   # -> float (metres); the range rule on one observation
def rule_scores(episode, references, lead)             # -> float64 array
def build_record(model, episodes, lead)                # model None = the range rule
def auc(positives, negatives, positive_weights=None, negative_weights=None)     # -> float or None
def alarm_threshold(controls)                          # -> float
def metrics(record)                                    # -> dict
def sparse_alarms(record, threshold)                   # -> dict
def bootstrap_difference(arm, other, episodes, resamples=2000, seed=0)          # -> dict
def verdict(arm_metrics, comparison, rule, arm_sparse_rates, baseline_sparse_rate, arm_auc1, comparison_auc1)
def main(argv=None)
```

1. **Windows.** A window is (reference step `r`, lead `L`), start `s = r − L + 1`. It is valid iff
   `s >= 0` and `goal_changed[s:r]` holds no true value; a window with no history is valid (`s == 0`),
   as in the planner. With `T = len − 1`:
   - an episode with any collision flag must have exactly one, on step `T`; otherwise
     `reference_windows` returns `None` (a label violation: counted and skipped);
   - crash episode: `crash` = `[T]` if valid, `early` = every valid `r` with `T − r > far`; the steps
     with `0 < T − r <= far` belong to no group;
   - other episodes: `no_crash` = every valid `r`.

   Each value is a sorted `int` array (possibly empty); all three keys are always present.
2. **Model score.** The hidden state at `s` comes from the real observations and actions since the last
   goal switch before `s` (steps `begin … s − 1`, where `begin` is one past the last true `goal_changed`
   index below `s`, else 0; the full history, not capped at 32; `None` when `s == begin`). From
   `observations[s]` the model is stepped `L` times along `actions[s … r]` on its own predictions. The
   probabilities are `sigmoid` of the lead head when `model.lead_steps` is not `None`
   (`return_lead=True`), else of the one-step head; no Platt map. `max` is the largest of the `L`
   values, `last` the one at step `r`. Batching is free; the results must match a step-by-step loop to 1e-5.
3. **Range rule** (per ray; approved 2026-11-27 and frozen: no tuned constant, no clamp, changed only by
   the user; it is computed in T8 step 4, before any training run). `predicted_clearance(observation,
   validity, lead)` reads one 44-D observation, in float64:
   - `ranges = observation[:32]` (metres). Channel `i = 8 · e + a` is the body-frame ray of elevation
     `(−45°, −15°, 15°, 45°)[e]` and azimuth `a · 45°`: row `i` of `dreamnav.env.lidar_directions()`.
   - `velocity = observation[32:35]` is the **world-frame** velocity (m/s); `observation[35:38]` is Euler
     roll, pitch, yaw. The rays turn with the whole body, so the world directions are, exactly as
     `dreamnav/data.py` lines 20–21 build them (the rotation is `Rz(yaw) · Ry(pitch) · Rx(roll)`):

     ```python
     rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler(observation[35:38].tolist()))).reshape(3, 3)
     rays = lidar_directions() @ rotation.T                 # [32, 3] world-frame unit vectors
     closing = rays @ velocity                              # m/s along each ray; positive = flying toward where the ray points
     clearance = ranges - closing * lead / 10               # 10 Hz steps; signed: a ray being flown away from grows
     ```

     with `import pybullet as p` and `from dreamnav.env import lidar_directions` at the top of the script.
   - It returns `float(clearance[validity].min())`: the smallest predicted clearance over the valid rays.

   `rule_scores`: the score of window (`r`, `L`) is `−predicted_clearance(observations[s],
   sensor_validity[s], L)` with `s = r − L + 1`. Nothing is read from step `s − 1`, so `s == 0` is not a
   special case. A step with no valid ray is not given a substitute: the minimum over an empty selection
   raises NumPy's `ValueError` (accepted at approval as it is, no designed message; the real sets hold
   no such step). Stage E reuses `predicted_clearance` on predicted and on real observations (gate 2).
4. `build_record(model, episodes, lead)` returns `{"crash": (episode_index, max_score), "early": (..),
   "no_crash": (..), "crash_last": array, "label_violations": int, "episodes": len(episodes)}`; each
   pair is two aligned arrays over all episodes in order (`int64`, `float64`); `crash_last` is aligned
   with `crash`. For the rule both scores are the rule score.
5. `auc`: probability that a positive outranks a negative, ties counting one half, each pair weighted by
   the product of its weights (default 1). `None` when either side has no weight.
6. `alarm_threshold(controls)`: with `v` sorted ascending and `n = len(v)`, `v[(95 · n + 99) // 100 − 1]`.
   An alarm is a score strictly above it.
7. `metrics(record)`: threshold from `early` and `no_crash` scores pooled. Returns `{"n_crash",
   "n_early", "n_no_crash", "episodes_crash", "episodes_early", "episodes_no_crash" (distinct episodes),
   "auc_early", "auc_no_crash", "threshold", "recall" (fraction of crash scores above the threshold),
   "false_alarm_early", "false_alarm_no_crash", "crash_last": {"n", "p50", "p90"}}`. Empty groups:
   `threshold` is `None` when there is no control at all; a rate (`recall`, the two false-alarm rates)
   is `None` when its group is empty or the threshold is `None`; `p50` and `p90` are `None` when there
   is no crash window (`n` is 0); an AUC is `None` per rule 5.
8. `sparse_alarms(record, threshold)`: over `record["no_crash"]` → `{"windows", "window_alarm_rate",
   "episodes" (with at least one window), "episode_alarm_rate" (with at least one alarm)}`; both rates
   are `None` when there is no window.
9. `bootstrap_difference(arm, other, episodes, ...)`: `arm` and `other` are lists of records over the
   same episode list. `rng = np.random.default_rng(seed)`; per resample `counts =
   np.bincount(rng.integers(0, episodes, episodes), minlength=episodes)`; a window's weight is its
   episode's count; statistic = mean over `arm` of weighted `auc(crash, early)` minus the same mean over
   `other`; a resample where any AUC is `None` is skipped. Returns `{"difference"` (unweighted),
   `"low", "high"` (`np.percentile` 2.5 and 97.5 of the kept statistics), `"resamples", "used",
   "excludes_zero": low > 0 or high < 0}`. When no resample is kept, `low` and `high` are `None` and
   `excludes_zero` is `False`; `difference` is `None` when an unweighted AUC is `None`.
10. `verdict(...)`: `arm_metrics` is the list of the arm's per-seed `metrics` at the gated lead;
    `comparison` and `rule` are `bootstrap_difference` results; `arm_sparse_rates` the per-seed sparse
    `window_alarm_rate`; `arm_auc1` / `comparison_auc1` seed means of `auc_early` at lead 1. Returns
    `{"mean_auc_early", "mean_recall", "mean_sparse_rate", "pass_1": mean_auc_early >= 0.75 and
    mean_recall >= 0.40, "pass_2": comparison["low"] > 0, "pass_3": rule["low"] > 0, "pass_4":
    mean_sparse_rate <= baseline_sparse_rate + 0.01 and max(arm_sparse_rates) <= 0.05, "guard_auc1":
    arm_auc1 >= comparison_auc1 − 0.03, "passed": all five}`.
11. `main`: `--worlds CKPT [CKPT ...]` (required), `--compare CKPT [CKPT ...]`, `--challenge DIR`
    (required), `--sparse DIR` (required), `--transfer DIR`, `--split` (default `val`), `--leads`
    (default `1 3 5 10`), `--gated-lead` (required, must be in `--leads` or it is added), `--baseline-json FILE`,
    `--output FILE` (required; refuses to overwrite). Each checkpoint is loaded with `load_world_model`
    and checked against each directory's manifest with `validate_config`. Writes

    ```
    {"split", "leads", "gated_lead", "counts": {"challenge": {"episodes", "crash_episodes",
       "no_crash_episodes", "label_violations"}, "sparse": {..}, "transfer": {..}},
     "models": {"<checkpoint path>": {"head": "lead" | "collision",
                                      "challenge": {"<L>": metrics}, "sparse": {"<L>": sparse_alarms},
                                      "transfer": {"<gated L>": metrics}}},      # --worlds then --compare
     "rule": {"challenge": {..}, "sparse": {..}, "transfer": {..}},
     "bootstrap": {"rule": .., "comparison": ..},        # at the gated lead; "comparison" only with --compare
     "verdict": ..}                                      # only with --compare and --baseline-json
    ```

    A model's sparse rates use that model's own challenge threshold at the same lead. The baseline
    sparse rate is `models[<the only model>]["sparse"][<gated L>]["window_alarm_rate"]` of the baseline
    file. Details:
    - `ValueError` containing `already exists` for an existing `--output`; `ValueError` containing
      `one model` for a `--baseline-json` with more than one model; `ValueError` when `--compare` and
      `--baseline-json` are given and 1 is not among the leads (the `AUC_1` guard needs it);
    - the gated lead is appended at the end of `leads` when missing;
    - sets are read from `DIR/<split>`; every checkpoint is checked against every set with
      `validate_config(checkpoint["env_config"], EnvConfig(**manifest["env_config"]))` before anything
      is scored, and nothing is written on a refusal;
    - `counts` exclude label-violation episodes from `crash_episodes` / `no_crash_episodes`;
    - the `transfer` keys (in `counts`, in every model and in `rule`) exist only when `--transfer` is given;
    - `torch.set_num_threads(1)` in `main`.

### Tests (literal; Claude commits these red)

`tests/test_lead_time.py`:

```python
import importlib.util
import inspect
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.model import GRUWorldModel


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lead_time = load("lead_time")


def make_model(seed, lead_steps=None):
    torch.manual_seed(seed)
    model = GRUWorldModel(lead_steps=lead_steps)
    with torch.no_grad():
        model.collision.weight.mul_(8)
        if lead_steps:
            model.lead.weight.mul_(8)
    return model.eval()


def make_episode(length, crash=False, switches=(), seed=0, layout_id=1_000_000):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(length + 1, 44)).astype(np.float32)
    obs[:, :32] = rng.uniform(0.5, 4.0, (length + 1, 32))
    collisions = np.zeros(length, dtype=bool)
    collisions[-1] = crash
    changed = np.zeros(length, dtype=bool)
    changed[list(switches)] = True
    ended = np.zeros(length, dtype=bool)
    ended[-1] = True
    return {"observations": obs[:-1], "next_observations": obs[1:],
            "actions": rng.uniform(-1, 1, (length, 4)).astype(np.float32), "collisions": collisions,
            "goal_changed": changed, "terminated": ended, "truncated": np.zeros(length, dtype=bool),
            "sensor_validity": np.ones((length, 32), dtype=bool), "layout_id": np.array(layout_id)}


def lists(groups):
    return {key: value.tolist() for key, value in groups.items()}


def test_reference_windows_literal():
    crash = make_episode(30, crash=True, switches=[12])              # T = 29
    assert lists(lead_time.reference_windows(crash, 5)) == {"crash": [29], "early": [4, 5, 6, 7, 8], "no_crash": []}
    assert lists(lead_time.reference_windows(crash, 1)) == {"crash": [29], "early": list(range(9)), "no_crash": []}
    assert lists(lead_time.reference_windows(crash, 10)) == {"crash": [29], "early": [], "no_crash": []}
    assert lists(lead_time.reference_windows(crash, 5, far=10))["early"] == list(range(4, 13)) + [17, 18]
    late_switch = make_episode(30, crash=True, switches=[27])
    assert lists(lead_time.reference_windows(late_switch, 5))["crash"] == []      # a switch inside [25, 29)
    assert lists(lead_time.reference_windows(late_switch, 2))["crash"] == [29]    # [28, 29) is clean
    assert lists(lead_time.reference_windows(make_episode(4, crash=True), 5)) == {"crash": [], "early": [], "no_crash": []}
    plain = make_episode(30, switches=[12])
    assert lists(lead_time.reference_windows(plain, 5)) == {"crash": [], "early": [],
                                                            "no_crash": list(range(4, 13)) + list(range(17, 30))}
    assert lead_time.reference_windows(plain, 5)["no_crash"].dtype.kind == "i"
    twice = make_episode(30, crash=True)
    twice["collisions"][10] = True
    middle = make_episode(30)
    middle["collisions"][10] = True
    assert lead_time.reference_windows(twice, 5) is None and lead_time.reference_windows(middle, 5) is None


def slow_scores(model, ep, r, lead):
    s = r - lead + 1
    begin = 0
    for t in range(s):
        if ep["goal_changed"][t]:
            begin = t + 1
    obs, act = torch.as_tensor(ep["observations"]), torch.as_tensor(ep["actions"])
    hidden, probs = None, []
    with torch.inference_mode():
        for t in range(begin, s):
            _, _, hidden = model.step(obs[t:t + 1], act[t:t + 1], hidden)
        current = obs[s:s + 1]
        for j in range(lead):
            if model.lead_steps is None:
                current, logit, hidden = model.step(current, act[s + j:s + j + 1], hidden)
            else:
                current, _, hidden, logit = model.step(current, act[s + j:s + j + 1], hidden, return_lead=True)
            probs.append(float(torch.sigmoid(logit[0])))
    return max(probs), probs[-1]


@pytest.mark.parametrize("lead_steps", [None, 5])
def test_model_scores_match_a_step_by_step_loop(lead_steps):
    torch.set_num_threads(1)
    model = make_model(1, lead_steps)
    episode = make_episode(45, switches=[12, 30], seed=3)
    for lead in (1, 3, 10):
        references = lead_time.reference_windows(episode, lead)["no_crash"]
        assert 0 in references or lead > 1                           # s == 0 is covered at lead 1
        highest, last = lead_time.model_scores(model, episode, references, lead)
        assert highest.dtype == np.float64 and highest.shape == last.shape == references.shape
        expected = np.array([slow_scores(model, episode, int(r), lead) for r in references])
        np.testing.assert_allclose(highest, expected[:, 0], rtol=0, atol=1e-5)
        np.testing.assert_allclose(last, expected[:, 1], rtol=0, atol=1e-5)
        assert highest.std() > 1e-3
    assert np.array_equal(*lead_time.model_scores(model, episode, np.array([20, 40]), 1))   # one step: max is last
    empty = lead_time.model_scores(model, episode, np.array([], dtype=int), 3)
    assert empty[0].shape == (0,) and empty[1].shape == (0,)
    if lead_steps:                                                   # the lead head is the one that is read
        plain = GRUWorldModel()
        plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("lead.")})
        other, _ = lead_time.model_scores(plain.eval(), episode, np.array([20, 40]), 3)
        mine, _ = lead_time.model_scores(model, episode, np.array([20, 40]), 3)
        assert not np.allclose(other, mine, atol=1e-4)


C15 = float(np.cos(np.deg2rad(15)))                                 # rays 8..23 are 15 degrees off the horizontal
S45 = float(np.sin(np.deg2rad(45)))


def rule_episode():
    episode = make_episode(10)
    episode["observations"][:, :32] = 4.0
    episode["observations"][:, 32:38] = 0.0                          # at rest, level, yaw 0
    return episode


def test_rule_scores_literal():
    episode = rule_episode()
    obs = episode["observations"]
    obs[4, 32:35] = [1.0, 0.0, 0.0]                                  # 1 m/s along world +x
    obs[4, 16] = 1.2                                                 # ray 16 (elevation 15, azimuth 0) points ahead: closing cos 15
    obs[4, 20] = 1.0                                                 # ray 20 (azimuth 180) points behind: the shortest range, opening
    obs[0, 32:35] = [0.0, 0.0, -1.0]                                 # s = 0: descending; rays 0..7 point 45 degrees down
    obs[3, :32] = 0.3                                                # the step before s = 4 is not read
    obs[6, 0] = 0.2
    episode["sensor_validity"][6, 0] = False                         # an invalid ray is ignored
    scores = lead_time.rule_scores(episode, np.array([8, 4, 9]), 5)  # s = 4, 0, 5
    assert scores.dtype == np.float64
    # s = 4: ray 16 gives 1.2 - 0.5 cos 15 = 0.717, ray 20 gives 1.0 + 0.5 cos 15; the rev-2 scalar rule gave -1.0 or lower
    assert scores.tolist() == pytest.approx([-(1.2 - C15 * 0.5), -(4.0 - S45 * 0.5), -4.0])
    assert lead_time.rule_scores(episode, np.array([4]), 1).tolist() == pytest.approx([-(1.0 + C15 * 0.1)])   # 0.1 s: ray 20 is the minimum
    assert lead_time.rule_scores(episode, np.array([6]), 1).tolist() == pytest.approx([-4.0])   # s = 6: the 0.2 ray is invalid
    clearance = lead_time.predicted_clearance(obs[4], episode["sensor_validity"][4], 5)
    assert type(clearance) is float and clearance == pytest.approx(1.2 - C15 * 0.5)
    obs[4, 32:35] = [-1.0, 0.0, 0.0]                                 # the other way: ray 20 closes
    assert lead_time.rule_scores(episode, np.array([8]), 5).tolist() == pytest.approx([-(1.0 - C15 * 0.5)])


@pytest.mark.parametrize("euler, velocity, ray, closing", [
    ((0.0, 0.0, np.pi / 2), (0.0, 1.0, 0.0), 16, C15),              # yaw 90: ray 16 points along world +y, 15 degrees up
    ((0.0, np.pi / 12, 0.0), (1.0, 0.0, 0.0), 16, 1.0),             # pitch +15: ray 16 is exactly world +x
    ((-np.pi / 12, 0.0, 0.0), (0.0, 1.0, 0.0), 18, 1.0),            # roll -15: ray 18 (azimuth 90) is exactly world +y
    ((0.0, np.pi / 12, np.pi / 2), (0.0, 1.0, 0.0), 16, 1.0)])      # pitch, then yaw: ray 16 is exactly world +y
def test_rule_rays_turn_with_the_body_and_the_velocity_is_in_the_world_frame(euler, velocity, ray, closing):
    episode = rule_episode()
    episode["observations"][4, 32:35] = velocity
    episode["observations"][4, 35:38] = euler
    episode["observations"][4, ray] = 1.2
    assert lead_time.rule_scores(episode, np.array([8]), 5).tolist() == pytest.approx([-(1.2 - closing * 0.5)], abs=1e-6)


def test_auc_threshold_metrics_and_sparse_alarms_literal():
    assert lead_time.auc([3, 2], [1, 2]) == pytest.approx(0.875)
    assert lead_time.auc([3, 2], [1, 2], positive_weights=[2, 0]) == pytest.approx(1.0)
    assert lead_time.auc([3, 2], [1, 2], positive_weights=[1, 3], negative_weights=[1, 1]) == pytest.approx(6.5 / 8)
    assert lead_time.auc([], [1.0]) is None and lead_time.auc([1.0], []) is None
    assert lead_time.auc([1.0], [1.0], negative_weights=[0]) is None
    assert lead_time.alarm_threshold(np.arange(1, 101)[::-1]) == 95   # 5 of 100 are above
    assert lead_time.alarm_threshold([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == 10
    assert lead_time.alarm_threshold(np.arange(1, 21)) == 19 and lead_time.alarm_threshold([7.0]) == 7.0
    index = lambda *values: np.array(values, dtype=np.int64)
    record = {"crash": (index(0, 1, 2, 3), np.array([.95, .9, .2, 1.0])),
              "early": (index(0, 0, 0, 1, 1, 1, 2, 2, 2, 2), np.arange(1, 11) / 10),
              "no_crash": (index(4, 4, 4, 4, 4, 5, 5, 5, 5, 5), np.full(10, .05)),
              "crash_last": np.array([.5, .1, .3, .7]), "label_violations": 0, "episodes": 6}
    result = lead_time.metrics(record)
    assert [result[k] for k in ("n_crash", "n_early", "n_no_crash")] == [4, 10, 10]
    assert [result[k] for k in ("episodes_crash", "episodes_early", "episodes_no_crash")] == [4, 3, 2]
    assert result["threshold"] == pytest.approx(0.9)                  # sorted pooled controls, index 18 of 20
    assert result["recall"] == 0.5                                    # .95 and 1.0; .9 is not above .9
    assert result["false_alarm_early"] == pytest.approx(0.1) and result["false_alarm_no_crash"] == 0.0
    assert result["auc_early"] == pytest.approx(28.5 / 40) and result["auc_no_crash"] == 1.0
    assert result["crash_last"] == {"n": 4, "p50": pytest.approx(0.4), "p90": pytest.approx(0.64)}
    empty = lead_time.metrics(record | {"crash": (index(), np.array([])), "crash_last": np.array([])})
    assert empty["recall"] is None and empty["auc_early"] is None and empty["crash_last"]["n"] == 0
    sparse = {"no_crash": (index(0, 0, 1, 1, 2), np.array([.1, .95, .2, .3, .99]))}
    assert lead_time.sparse_alarms(sparse, 0.9) == {"windows": 5, "window_alarm_rate": pytest.approx(0.4),
                                                    "episodes": 3, "episode_alarm_rate": pytest.approx(2 / 3)}
    assert lead_time.sparse_alarms(sparse, 0.95)["window_alarm_rate"] == pytest.approx(0.2)   # strict >


def test_build_record_counts_and_values():
    torch.set_num_threads(1)
    model = make_model(1)
    violation = make_episode(30, seed=9)
    violation["collisions"][3] = True
    episodes = [make_episode(40, crash=True, seed=1), make_episode(30, seed=2), violation, make_episode(8, crash=True, seed=4)]
    record = lead_time.build_record(model, episodes, 5)
    assert record["label_violations"] == 1 and record["episodes"] == 4
    assert record["crash"][0].tolist() == [0, 3] and record["crash"][0].dtype == np.int64
    assert record["early"][0].tolist() == [0] * 15 and record["no_crash"][0].tolist() == [1] * 26
    highest, last = lead_time.model_scores(model, episodes[0], np.array([39]), 5)
    assert record["crash"][1][0] == pytest.approx(highest[0], abs=1e-6)
    assert record["crash_last"].tolist() == pytest.approx([last[0], lead_time.model_scores(model, episodes[3], np.array([7]), 5)[1][0]], abs=1e-6)
    early, _ = lead_time.model_scores(model, episodes[0], np.arange(4, 19), 5)
    np.testing.assert_allclose(record["early"][1], early, atol=1e-6)
    rule = lead_time.build_record(None, episodes, 5)
    np.testing.assert_allclose(rule["no_crash"][1], lead_time.rule_scores(episodes[1], np.arange(4, 30), 5))
    np.testing.assert_allclose(rule["crash_last"], rule["crash"][1])


def random_record(seed, episodes=12):
    rng = np.random.default_rng(seed)
    crash = np.arange(0, episodes, 2, dtype=np.int64)
    early = np.repeat(crash, 4)
    return {"crash": (crash, rng.normal(0.5, 1, len(crash))), "early": (early, rng.normal(0, 1, len(early))),
            "no_crash": (np.array([1, 1, 3], dtype=np.int64), rng.normal(0, 1, 3))}


def slow_bootstrap(arm, other, episodes, resamples, seed):
    rng = np.random.default_rng(seed)

    def statistic(records, counts):
        values = [lead_time.auc(np.repeat(r["crash"][1], counts[r["crash"][0]]),
                                np.repeat(r["early"][1], counts[r["early"][0]])) for r in records]
        return None if any(v is None for v in values) else float(np.mean(values))

    kept = []
    for _ in range(resamples):
        counts = np.bincount(rng.integers(0, episodes, episodes), minlength=episodes)
        left, right = statistic(arm, counts), statistic(other, counts)
        if left is not None and right is not None:
            kept.append(left - right)
    return kept


def test_bootstrap_matches_a_literal_resampling():
    arm, other = [random_record(1), random_record(2), random_record(3)], [random_record(4)]
    result = lead_time.bootstrap_difference(arm, other, 12, resamples=200, seed=5)
    kept = slow_bootstrap(arm, other, 12, 200, 5)
    assert result["resamples"] == 200 and result["used"] == len(kept) and 0 < len(kept) <= 200
    assert result["low"] == pytest.approx(np.percentile(kept, 2.5), abs=1e-9)
    assert result["high"] == pytest.approx(np.percentile(kept, 97.5), abs=1e-9)
    point = np.mean([lead_time.auc(r["crash"][1], r["early"][1]) for r in arm]) - lead_time.auc(other[0]["crash"][1], other[0]["early"][1])
    assert result["difference"] == pytest.approx(point, abs=1e-9)
    assert result["excludes_zero"] == (result["low"] > 0 or result["high"] < 0)
    assert lead_time.bootstrap_difference(arm, other, 12, resamples=200, seed=6)["low"] != result["low"]
    same = lead_time.bootstrap_difference(arm, arm, 12, resamples=50, seed=0)
    assert same["difference"] == 0 and same["low"] == 0 and same["high"] == 0 and same["excludes_zero"] is False


def test_verdict_literal():
    good = [{"auc_early": 0.80, "recall": 0.45}, {"auc_early": 0.76, "recall": 0.41}, {"auc_early": 0.75, "recall": 0.40}]
    beats = {"low": 0.01, "high": 0.2}
    arguments = dict(arm_metrics=good, comparison=beats, rule=beats, arm_sparse_rates=[0.02, 0.03, 0.04],
                     baseline_sparse_rate=0.025, arm_auc1=0.86, comparison_auc1=0.88)
    result = lead_time.verdict(**arguments)
    assert result["mean_auc_early"] == pytest.approx(0.77) and result["mean_recall"] == pytest.approx(0.42)
    assert result["mean_sparse_rate"] == pytest.approx(0.03)
    assert [result[k] for k in ("pass_1", "pass_2", "pass_3", "pass_4", "guard_auc1", "passed")] == [True] * 6
    changes = [("pass_1", dict(arm_metrics=[{"auc_early": 0.74, "recall": 0.9}] * 3)),
               ("pass_1", dict(arm_metrics=[{"auc_early": 0.9, "recall": 0.39}] * 3)),
               ("pass_2", dict(comparison={"low": 0.0, "high": 0.2})),
               ("pass_2", dict(comparison={"low": -0.2, "high": -0.1})),
               ("pass_3", dict(rule={"low": -0.01, "high": 0.2})),
               ("pass_4", dict(arm_sparse_rates=[0.02, 0.03, 0.06], baseline_sparse_rate=0.05)),
               ("pass_4", dict(arm_sparse_rates=[0.04, 0.04, 0.04], baseline_sparse_rate=0.02)),
               ("guard_auc1", dict(arm_auc1=0.84))]
    for key, change in changes:
        result = lead_time.verdict(**(arguments | change))
        failed = [k for k in ("pass_1", "pass_2", "pass_3", "pass_4", "guard_auc1") if not result[k]]
        assert failed == [key] and result["passed"] is False


def write_set(root, episodes, split="val"):
    directory = root / split
    directory.mkdir(parents=True)
    for index, episode in enumerate(episodes):
        np.savez(directory / f"episode-{index:06d}.npz", **episode)
    (directory / "manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig()), "split": split}))
    return root


def save(path, seed, lead_steps=None):
    checkpoint = {"model": make_model(seed, lead_steps).state_dict(), "env_config": asdict(EnvConfig()),
                  "train_layout_ids": [0], "val_layout_ids": [1_000_000], "train_transitions": 100}
    torch.save(checkpoint | ({"lead_steps": lead_steps} if lead_steps else {}), path)
    return str(path)


def test_main_writes_the_report(tmp_path):
    torch.set_num_threads(1)
    challenge_episodes = [make_episode(45, crash=True, seed=i) for i in range(4)] + [make_episode(30, seed=10)]
    challenge = write_set(tmp_path / "challenge", challenge_episodes)
    sparse = write_set(tmp_path / "sparse", [make_episode(30, seed=20), make_episode(30, seed=21)])
    transfer = write_set(tmp_path / "transfer", [make_episode(45, crash=True, seed=30), make_episode(30, seed=31)])
    baseline, other = save(tmp_path / "base.pt", 1), save(tmp_path / "other.pt", 2)
    arm = [save(tmp_path / "arm0.pt", 3, 5), save(tmp_path / "arm1.pt", 4, 5)]
    common = ["--challenge", str(challenge), "--sparse", str(sparse), "--transfer", str(transfer),
              "--leads", "1", "5", "--gated-lead", "5"]
    assert lead_time.main(["--worlds", baseline, "--output", str(tmp_path / "base.json")] + common) == 0
    base = json.loads((tmp_path / "base.json").read_text())
    assert base["leads"] == [1, 5] and base["gated_lead"] == 5 and base["split"] == "val"
    assert base["counts"]["challenge"] == {"episodes": 5, "crash_episodes": 4, "no_crash_episodes": 1, "label_violations": 0}
    assert set(base["models"]) == {baseline} and base["models"][baseline]["head"] == "collision"
    assert "verdict" not in base and set(base["bootstrap"]) == {"rule"}
    model = make_model(1)
    record = lead_time.build_record(model, challenge_episodes, 5)
    expected = lead_time.metrics(record)
    got = base["models"][baseline]["challenge"]["5"]
    assert got["n_crash"] == 4 and got["n_early"] == 4 * 20 and got["n_no_crash"] == 26
    for key in ("auc_early", "auc_no_crash", "threshold", "recall"):
        assert got[key] == pytest.approx(expected[key], abs=1e-6)
    sparse_record = lead_time.build_record(model, [make_episode(30, seed=20), make_episode(30, seed=21)], 5)
    assert base["models"][baseline]["sparse"]["5"] == pytest.approx(lead_time.sparse_alarms(sparse_record, expected["threshold"]), abs=1e-6)
    assert set(base["models"][baseline]["transfer"]) == {"5"} and set(base["rule"]["challenge"]) == {"1", "5"}
    rule = lead_time.metrics(lead_time.build_record(None, challenge_episodes, 5))
    assert base["rule"]["challenge"]["5"]["auc_early"] == pytest.approx(rule["auc_early"], abs=1e-9)
    assert lead_time.main(["--worlds", *arm, "--compare", baseline, other, "--baseline-json", str(tmp_path / "base.json"),
                           "--output", str(tmp_path / "arm.json")] + common) == 0
    report = json.loads((tmp_path / "arm.json").read_text())
    assert list(report["models"]) == arm + [baseline, other]
    assert [report["models"][path]["head"] for path in arm] == ["lead", "lead"]
    assert set(report["bootstrap"]) == {"rule", "comparison"} and report["bootstrap"]["rule"]["resamples"] == 2000
    verdict = report["verdict"]
    assert set(verdict) == {"mean_auc_early", "mean_recall", "mean_sparse_rate", "pass_1", "pass_2", "pass_3",
                            "pass_4", "guard_auc1", "passed"}
    aucs = [report["models"][path]["challenge"]["5"]["auc_early"] for path in arm]
    assert verdict["mean_auc_early"] == pytest.approx(np.mean(aucs))
    assert verdict["pass_2"] == (report["bootstrap"]["comparison"]["low"] > 0)
    with pytest.raises(ValueError, match="already exists"):
        lead_time.main(["--worlds", baseline, "--output", str(tmp_path / "base.json")] + common)
    with pytest.raises(ValueError, match="one model"):
        lead_time.main(["--worlds", *arm, "--compare", baseline, "--baseline-json", str(tmp_path / "arm.json"),
                        "--output", str(tmp_path / "x.json")] + common)


@pytest.mark.parametrize("lead_steps", [None, 5])
def test_history_longer_than_a_training_window(lead_steps):
    torch.set_num_threads(1)
    model = make_model(1, lead_steps)
    with torch.no_grad():
        model.gru.bias_hh_l0[128:256] += 3.0                         # slow update gate: the state remembers ~20 steps
    episode = make_episode(80, seed=4)                               # no switch: up to 79 steps of history
    references = np.array([40, 60, 79])
    highest, last = lead_time.model_scores(model, episode, references, 3)
    expected = np.array([slow_scores(model, episode, int(r), 3) for r in references])
    np.testing.assert_allclose(highest, expected[:, 0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(last, expected[:, 1], rtol=0, atol=1e-6)
    # the check has teeth only if a 32-step history gives a different score
    obs, act = torch.as_tensor(episode["observations"]), torch.as_tensor(episode["actions"])
    with torch.inference_mode():
        hidden = None
        for t in range(77 - 32, 77):
            _, _, hidden = model.step(obs[t:t + 1], act[t:t + 1], hidden)
        current, probs = obs[77:78], []
        for j in range(3):
            out = model.step(current, act[77 + j:78 + j], hidden, **({"return_lead": True} if lead_steps else {}))
            current, hidden = out[0], out[2]
            probs.append(float(torch.sigmoid(out[3 if lead_steps else 1][0])))
    assert abs(max(probs) - expected[2, 0]) > 1e-5


def test_bootstrap_skips_resamples_without_a_crash_or_control():
    rng = np.random.default_rng(0)
    record = {"crash": (np.array([0]), rng.normal(1, 1, 1)), "early": (np.array([0, 1, 1]), rng.normal(0, 1, 3)),
              "no_crash": (np.array([2]), rng.normal(0, 1, 1))}
    other = {"crash": (np.array([0]), rng.normal(0, 1, 1)), "early": (np.array([0, 1, 1]), rng.normal(0, 1, 3)),
             "no_crash": (np.array([2]), rng.normal(0, 1, 1))}
    result = lead_time.bootstrap_difference([record], [other], 3, resamples=300, seed=1)
    kept = slow_bootstrap([record], [other], 3, 300, 1)
    assert result["used"] == len(kept) and 150 < len(kept) < 250     # episode 0 is missing in (2/3)^3 = 30 %
    assert result["low"] == pytest.approx(np.percentile(kept, 2.5), abs=1e-9)
    assert result["high"] == pytest.approx(np.percentile(kept, 97.5), abs=1e-9)


def test_verdict_boundaries():
    arguments = dict(arm_metrics=[{"auc_early": 0.75, "recall": 0.40}], comparison={"low": 0.01, "high": 0.2},
                     rule={"low": 0.01, "high": 0.2}, arm_sparse_rates=[0.05], baseline_sparse_rate=0.05,
                     arm_auc1=0.5, comparison_auc1=0.5)
    result = lead_time.verdict(**arguments)
    assert result["pass_1"] is True and result["pass_4"] is True and result["passed"] is True


def test_main_feeds_the_verdict_and_the_bootstrap_with_the_right_numbers(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    challenge_episodes = [make_episode(45, crash=True, seed=i) for i in range(4)] + [make_episode(30, seed=10)]
    sparse_episodes = [make_episode(30, seed=20), make_episode(30, seed=21)]
    challenge = write_set(tmp_path / "challenge", challenge_episodes)
    sparse = write_set(tmp_path / "sparse", sparse_episodes)
    baseline, other = save(tmp_path / "base.pt", 1), save(tmp_path / "other.pt", 2)
    arm = [save(tmp_path / "arm0.pt", 3, 5), save(tmp_path / "arm1.pt", 4, 5)]
    common = ["--challenge", str(challenge), "--sparse", str(sparse), "--leads", "1", "3", "--gated-lead", "5"]
    assert lead_time.main(["--worlds", baseline, "--output", str(tmp_path / "base.json")] + common) == 0
    base = json.loads((tmp_path / "base.json").read_text())
    assert base["leads"] == [1, 3, 5]                                # the gated lead is added at the end
    assert "transfer" not in base["counts"] and "transfer" not in base["models"][baseline]
    rule_record = lead_time.build_record(None, challenge_episodes, 5)
    rule = lead_time.metrics(rule_record)
    assert base["rule"]["sparse"]["5"] == pytest.approx(
        lead_time.sparse_alarms(lead_time.build_record(None, sparse_episodes, 5), rule["threshold"]), abs=1e-9)
    real, seen = lead_time.verdict, []

    def spy(*args, **kwargs):
        seen.append(inspect.signature(real).bind(*args, **kwargs).arguments)
        return real(*args, **kwargs)

    monkeypatch.setattr(lead_time, "verdict", spy)
    assert lead_time.main(["--worlds", *arm, "--compare", baseline, other, "--baseline-json", str(tmp_path / "base.json"),
                           "--output", str(tmp_path / "arm.json")] + common) == 0
    report = json.loads((tmp_path / "arm.json").read_text())
    models = {baseline: make_model(1), other: make_model(2), arm[0]: make_model(3, 5), arm[1]: make_model(4, 5)}
    records = {path: lead_time.build_record(model, challenge_episodes, 5) for path, model in models.items()}
    expected_rule = lead_time.bootstrap_difference([records[p] for p in arm], [rule_record], 5)
    expected_comparison = lead_time.bootstrap_difference([records[p] for p in arm], [records[baseline], records[other]], 5)
    assert expected_rule != expected_comparison
    assert report["bootstrap"]["rule"] == pytest.approx(expected_rule, abs=1e-6)
    assert report["bootstrap"]["comparison"] == pytest.approx(expected_comparison, abs=1e-6)
    at_one = lead_time.bootstrap_difference([lead_time.build_record(models[p], challenge_episodes, 1) for p in arm],
                                            [lead_time.build_record(None, challenge_episodes, 1)], 5)
    assert at_one["difference"] != pytest.approx(expected_rule["difference"], abs=1e-6)
    (call,) = seen
    at = lambda path, lead, name, key: report["models"][path][name][str(lead)][key]
    assert call["arm_metrics"] == [report["models"][p]["challenge"]["5"] for p in arm]
    assert call["comparison"] == pytest.approx(expected_comparison, abs=1e-6)
    assert call["rule"] == pytest.approx(expected_rule, abs=1e-6)
    assert list(call["arm_sparse_rates"]) == [at(p, 5, "sparse", "window_alarm_rate") for p in arm]
    assert call["baseline_sparse_rate"] == base["models"][baseline]["sparse"]["5"]["window_alarm_rate"]
    assert call["arm_auc1"] == pytest.approx(np.mean([at(p, 1, "challenge", "auc_early") for p in arm]))
    assert call["comparison_auc1"] == pytest.approx(np.mean([at(p, 1, "challenge", "auc_early") for p in (baseline, other)]))
    # the fixture separates the readings a wrong main could take
    assert call["arm_auc1"] != pytest.approx(np.mean([at(p, 5, "challenge", "auc_early") for p in arm]))
    assert call["baseline_sparse_rate"] != base["models"][baseline]["sparse"]["1"]["window_alarm_rate"]
    assert list(call["arm_sparse_rates"]) != [at(p, 5, "sparse", "window_alarm_rate") for p in (baseline, other)]


def test_main_refuses_a_set_recorded_with_another_env_config(tmp_path):
    challenge = write_set(tmp_path / "challenge", [make_episode(45, crash=True, seed=0), make_episode(30, seed=1)])
    sparse = write_set(tmp_path / "sparse", [make_episode(30, seed=2)])
    (tmp_path / "sparse/val/manifest.json").write_text(json.dumps({"env_config": asdict(EnvConfig(max_speed_xy=0.5))}))
    with pytest.raises(ValueError):
        lead_time.main(["--worlds", save(tmp_path / "w.pt", 1), "--challenge", str(challenge), "--sparse", str(sparse),
                        "--leads", "1", "--gated-lead", "1", "--output", str(tmp_path / "o.json")])
    assert not (tmp_path / "o.json").exists()
```

### Acceptance

1. `tests/test_lead_time.py` passes; full suite passes.
2. Baseline reproduction (Claude, real data, before T8 step 4): the command (`lead_time.py --worlds $W
   --challenge data/val-mpc-challenge --sparse data/val-mpc-sparse --output /tmp/p04w-lead-check.json`)
   with `--leads 1 3 5 10 --gated-lead 5` gives 180 episodes, 169 crash, 11 no-crash, 0 label violations on
   `val-mpc-challenge`, and `crash_last` `n`, `p50`, `p90` equal to `$G/replay/crash_risk.json`
   `tables.val[L].at_anchor.crash` to 1e-4 for L = 1, 3, 5, 10 (review B: agreement to 2.6e-8;
   n = 169, 169, 169, 167). AUCs are not compared: the replay scored a seeded sample of controls drawn
   by another rule. A mismatch stops the task and is reported.
3. Known-bads: validity `goal_changed[s:r + 1]`; history capped at 32; history not reset at a goal
   switch; hidden carried from before the switch; `max` over `L + 1` or `L − 1` steps; one-step head read
   on a lead model; early controls `T − r >= 20`; early controls taken from non-crash episodes; crash
   window accepted with a switch inside; rule's closing speed with the wrong sign; rule minimum over
   invalid rays; the rev-2 scalar rule (shortest range minus the change of the shortest range); closing
   speed clamped at 0; rays not rotated (body-frame rays against the world velocity); yaw-only rotation;
   rotation transposed; rotation order reversed; rule read at `r` instead of `s`; the closing term not
   scaled by `lead / 10`; threshold from `np.percentile` (interpolated); threshold from early controls only;
   alarms with `>=`; AUC ties as 0 or 1; bootstrap resampling windows, not episodes; bootstrap drawing a
   separate resample per model; `pass_2` on `excludes_zero` (a significantly worse arm passes);
   `pass_4` on the mean only; sparse rate with the sparse set's own threshold; a `None` AUC counted as
   0.5 in the bootstrap; bootstrap or verdict read at a lead other than the gated one; baseline sparse
   rate read at lead 1; arm sparse rates taken from the `--compare` models; `validate_config` skipped.

Commits: `Add failing lead-time evaluation tests`, `Add the lead-time evaluation script`.

## T6 — `scripts/braking.py` (required lead)

Files (Qwen): `scripts/braking.py` (new). Tests (Claude): `tests/test_braking.py` (new).

### Interfaces

```python
def typical_speed(position_arrays, hz=10)             # -> float: 90th percentile of per-step speed
def steady_step(speeds)                               # -> int or None
def braking_count(positions, tolerance=0.05)          # -> int
def gated_lead(count)                                 # -> {"B", "required_lead", "gated_lead"}
def measure(direction, speed, config=None)            # -> dict; direction "forward" | "sideways" | "diagonal"
def main(argv=None)
```

1. `typical_speed`: `np.percentile` (90) of `‖p[i + 1] − p[i]‖ · hz` pooled over every step of every array.
2. `steady_step(speeds)`: the smallest `n >= 10` with `max(speeds[n − 5:n]) − min(speeds[n − 5:n]) < 0.01`
   (`speeds[i]` is the speed of step `i + 1`), else `None`.
3. `braking_count(positions)`: `positions[0]` is where the first zero action is issued, `positions[n]`
   the position after `n` zero-action steps, the last entry the resting position. Returns the smallest
   `n` with `‖positions[n] − positions[-1]‖ <= tolerance`.
4. `gated_lead(count)`: `required_lead = count + 1`; `gated_lead` = the smallest of 3, 5, 10 that is
   `>= required_lead`, `None` if `required_lead > 10`.
5. `measure`: `config = config or EnvConfig(scenario="empty")`. `ValueError` containing `max_speed`
   when the action would exceed 1 in magnitude: `speed > max_speed_xy` for forward and sideways,
   `speed > sqrt(2) · max_speed_xy` for diagonal (the limit itself is allowed; the check comes before
   the flight). Then `DreamNavEnv(config)`, `reset(seed=900_600)`. Action
   `[speed / max_speed_xy, 0, 0, 0]` (forward), `[0, speed / max_speed_xy, 0, 0]` (sideways) or
   `[c, c, 0, 0]` with `c = speed / (sqrt(2) · max_speed_xy)` (diagonal) until
   `steady_step` of the speeds so far (from `info["position"]` differences × `navigation_hz`) is not
   `None`, at most 40 steps (`RuntimeError` containing `steady` otherwise). Then the zero action until
   the speed has been below 0.01 m/s for 5 consecutive steps, at most 100 steps (`RuntimeError`
   containing `rest`). A terminated or truncated step at any point is a `RuntimeError` containing
   `ended`. Returns `{"direction", "commanded_speed", "steady_speed" (last speed before braking),
   "steps_to_steady", "braking_count", "stopping_distance_m" (‖rest − positions[0]‖)}`. The
   environment is closed in a `finally`.
6. `main`: `--data SPLIT_DIR [SPLIT_DIR ...]` (split directories, e.g. `data/mpc-train-challenge/train`;
   required), `--output FILE` (required). Reads `positions` of every episode of every directory,
   computes `v90` over all of them, measures forward and sideways at `min(v90, max_speed_xy)` and
   diagonal at `min(v90, sqrt(2) · max_speed_xy)` (`max_speed_xy` of `EnvConfig(scenario="empty")`;
   `measure` is called as `measure(direction, speed)`), and writes `{"v90" (the logged value, not
   capped), "data", "forward", "sideways", "diagonal", "B" (largest of the three counts),
   "required_lead", "gated_lead"}`.

### Tests (literal; Claude commits these red)

`tests/test_braking.py`:

```python
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

import dreamnav.env as env_module


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


braking = load("braking")
DIAGONAL = 0.8 * math.sqrt(2)                                        # the largest diagonal speed, m/s


def line(*xs):
    return np.array([[x, 0.0, 1.0] for x in xs])


def test_typical_speed_literal():
    first = line(0, .1, .3, .6, 1.0, 1.5, 2.1)                       # speeds 1..6
    second = np.array([[0, 0, 0], [0, .7, 0], [0, .7, .8], [.9, .7, .8], [.9, 1.7, .8], [.9, 1.7, 1.9]])   # 7..11
    assert braking.typical_speed([first, second]) == pytest.approx(10.0)
    assert braking.typical_speed([first]) == pytest.approx(5.5)
    assert braking.typical_speed([first], hz=20) == pytest.approx(11.0)
    third = np.array([[0, 0, 0], [0, 0, 1.2], [0, 0, 2.5], [0, 0, 3.9]])     # vertical: 12, 13, 14
    assert braking.typical_speed([first, third]) == pytest.approx(13.2)      # pooled, all three axes
    assert braking.typical_speed([first, second[:2]]) == pytest.approx(6.4)  # not the mean of 5.5 and 7


def test_steady_step_literal():
    ramp = [0.1 * i for i in range(0, 8)]                            # 8 steps, 0.0 … 0.7
    assert braking.steady_step(ramp + [0.8] * 5) == 13               # five equal speeds end at step 13
    assert braking.steady_step(ramp + [0.8] * 4) is None
    assert braking.steady_step([0.5] * 9) is None and braking.steady_step([0.5] * 10) == 10
    assert braking.steady_step(ramp + [0.80, 0.805, 0.809, 0.80, 0.80]) == 13
    assert braking.steady_step(ramp + [0.80, 0.81, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80]) == 15   # 0.01 is not < 0.01
    # 0.01 - 0 is exactly 0.01 in floating point (0.81 - 0.80 is not): the window ending at step 10 is not steady.
    assert braking.steady_step([0.5] * 5 + [0.01, 0, 0, 0, 0, 0]) == 11
    assert braking.steady_step([0.5] * 10 + [0.9] * 3) == 10         # the first steady step, not the latest window


def test_braking_count_and_gated_lead_literal():
    assert braking.braking_count(line(0, .3, .5, .6, .65, .68, .69, .69, .69)) == 4
    assert braking.braking_count(line(0, .3, .5, .6, .64, .68, .69, .69)) == 4       # 0.05 away counts
    assert braking.braking_count(line(0, .3, .5, .6, .65, .68, .69), tolerance=0.1) == 3
    assert braking.braking_count(line(1, 1, 1)) == 0
    sideways = np.array([[0, y, 1.0] for y in (0, .3, .5, .6, .65, .69, .69)])
    assert braking.braking_count(sideways) == 4
    # dyadic values: 1.0 - 0.875 is exactly 0.125, so "<=" and "<" differ.
    assert braking.braking_count(line(0, .5, .75, .875, 1.0), tolerance=0.125) == 3
    # the rest position is the LAST entry, not the one before it.
    assert braking.braking_count(line(0, .5, .75, .875, 1.0, 1.0625), tolerance=0.125) == 4
    # the first step inside the tolerance counts, even if the drone leaves it again (overshoot).
    assert braking.braking_count(line(0, 1.0, 1.25, 1.0), tolerance=0.125) == 1
    table = {0: 3, 2: 3, 3: 5, 4: 5, 5: 10, 9: 10, 10: None, 15: None}
    for count, gated in table.items():
        assert braking.gated_lead(count) == {"B": count, "required_lead": count + 1, "gated_lead": gated}


@pytest.mark.parametrize("direction", ["forward", "sideways", "diagonal"])
def test_measure_in_the_simulator(direction):
    result = braking.measure(direction, 0.5)
    assert set(result) == {"direction", "commanded_speed", "steady_speed", "steps_to_steady", "braking_count",
                           "stopping_distance_m"}
    assert result["direction"] == direction and result["commanded_speed"] == 0.5
    assert 10 <= result["steps_to_steady"] <= 40
    assert abs(result["steady_speed"] - 0.5) < 0.05                  # the commanded speed is reached
    assert type(result["braking_count"]) is int and 0 <= result["braking_count"] <= 40
    assert 0.01 < result["stopping_distance_m"] < 2.0
    assert braking.measure(direction, 0.5) == result                 # deterministic


def test_measure_refuses_a_speed_above_the_axis_limit():
    for direction, speed in (("forward", 0.9), ("sideways", 0.9), ("diagonal", 1.2)):
        with pytest.raises(ValueError, match="max_speed"):
            braking.measure(direction, speed)
    assert braking.measure("forward", 0.8)["commanded_speed"] == 0.8             # the limit itself is allowed
    top = braking.measure("diagonal", DIAGONAL)                                  # above 0.8: both axes at full command
    assert top["commanded_speed"] == DIAGONAL and abs(top["steady_speed"] - DIAGONAL) < 0.05


ACTIONS = [("forward", [0.625, 0, 0, 0]), ("sideways", [0, 0.625, 0, 0]),
           ("diagonal", [0.5 / DIAGONAL, 0.5 / DIAGONAL, 0, 0])]


@pytest.mark.parametrize("direction, expected", ACTIONS)
def test_measure_actions_and_numbers(direction, expected, monkeypatch):
    log = []
    real_step, real_reset = env_module.DreamNavEnv.step, env_module.DreamNavEnv.reset

    def step(self, action):
        out = real_step(self, action)
        log.append((np.array(action, dtype=float), out[4]["position"].copy()))
        return out

    def reset(self, *args, **kwargs):
        out = real_reset(self, *args, **kwargs)
        log.append((None, out[1]["position"].copy()))
        return out

    monkeypatch.setattr(env_module.DreamNavEnv, "step", step)
    monkeypatch.setattr(env_module.DreamNavEnv, "reset", reset)
    result = braking.measure(direction, 0.5)
    assert log[0][0] is None and all(a is not None for a, _ in log[1:])      # one reset, first
    actions = [a for a, _ in log[1:]]
    positions = np.array([p for _, p in log])
    k = result["steps_to_steady"]
    assert len(actions) > k and all(np.allclose(a, expected) for a in actions[:k])
    assert all(not a.any() for a in actions[k:])
    speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) * 10
    assert result["steady_speed"] == pytest.approx(speeds[k - 1])
    assert (speeds[-5:] < 0.01).all() and speeds[-6] >= 0.01                 # stops at the first 5 slow steps
    assert result["stopping_distance_m"] == pytest.approx(np.linalg.norm(positions[-1] - positions[k]))
    assert result["stopping_distance_m"] < speeds[k:].sum() / 10 - 1e-4      # a distance, not the path length
    assert result["braking_count"] == braking.braking_count(positions[k:])


def test_main_writes_the_report(tmp_path):
    directory = tmp_path / "set/train"
    directory.mkdir(parents=True)
    np.savez(directory / "episode-000000.npz", positions=line(*np.arange(0, 1.05, 0.05)))   # 0.5 m/s throughout
    assert braking.main(["--data", str(directory), "--output", str(tmp_path / "braking.json")]) == 0
    report = json.loads((tmp_path / "braking.json").read_text())
    assert set(report) == {"v90", "data", "forward", "sideways", "diagonal", "B", "required_lead", "gated_lead"}
    assert report["v90"] == pytest.approx(0.5) and report["data"] == [str(directory)]
    assert report["B"] == max(report[name]["braking_count"] for name in ("forward", "sideways", "diagonal"))
    assert report["required_lead"] == report["B"] + 1
    for name in ("forward", "sideways", "diagonal"):
        assert report[name] == pytest.approx(braking.measure(name, report["v90"]))


def fake_measure(calls, counts):
    def fake(direction, speed, *args, **kwargs):
        calls.append((direction, speed))
        return {"direction": direction, "commanded_speed": speed, "steady_speed": speed, "steps_to_steady": 12,
                "braking_count": counts[direction], "stopping_distance_m": 0.1}
    return fake


def test_main_pools_every_directory_and_takes_the_largest_count(tmp_path, monkeypatch):
    slow, fast = tmp_path / "slow/train", tmp_path / "fast/train"
    for directory, step in ((slow, 0.05), (fast, 0.07)):
        directory.mkdir(parents=True)
        np.savez(directory / "episode-000000.npz", positions=line(*(step * np.arange(21))))
    cases = [({"forward": 2, "sideways": 4, "diagonal": 1}, 5), ({"forward": 4, "sideways": 2, "diagonal": 3}, 5),
             ({"forward": 1, "sideways": 2, "diagonal": 5}, 10), ({"forward": 1, "sideways": 2, "diagonal": 1}, 3)]
    for index, (counts, gated) in enumerate(cases):
        calls = []
        monkeypatch.setattr(braking, "measure", fake_measure(calls, counts))
        out = tmp_path / f"braking{index}.json"
        assert braking.main(["--data", str(slow), str(fast), "--output", str(out)]) == 0
        report = json.loads(out.read_text())
        assert report["v90"] == pytest.approx(0.7) and report["data"] == [str(slow), str(fast)]
        assert len(calls) == 3 and dict(calls) == {name: pytest.approx(0.7) for name in ("forward", "sideways", "diagonal")}
        assert report["B"] == max(counts.values()) and report["gated_lead"] == gated
        assert [report[name]["braking_count"] for name in ("forward", "sideways", "diagonal")] == list(counts.values())


@pytest.mark.parametrize("step, diagonal", [(0.1, 1.0), (0.12, DIAGONAL)])
def test_main_caps_the_commanded_speeds_at_the_axis_limit(tmp_path, monkeypatch, step, diagonal):
    directory = tmp_path / "set/train"
    directory.mkdir(parents=True)
    np.savez(directory / "episode-000000.npz", positions=line(*(step * np.arange(21))))   # v90 = 10 * step, above 0.8
    calls = []
    monkeypatch.setattr(braking, "measure", fake_measure(calls, {"forward": 2, "sideways": 2, "diagonal": 2}))
    assert braking.main(["--data", str(directory), "--output", str(tmp_path / "braking.json")]) == 0
    report = json.loads((tmp_path / "braking.json").read_text())
    assert report["v90"] == pytest.approx(10 * step)                 # the report keeps the logged speed
    assert len(calls) == 3 and dict(calls) == {"forward": pytest.approx(0.8), "sideways": pytest.approx(0.8),
                                               "diagonal": pytest.approx(diagonal)}
    assert report["forward"]["commanded_speed"] == pytest.approx(0.8)
```

### Acceptance

1. `tests/test_braking.py` passes; full suite passes.
2. Known-bads: speed without `× hz`; percentile 95; `steady_step` window of 4 or 6; `<=` in the steady
   test; `braking_count` measured from the last position before rest instead of the rest position;
   tolerance strict `<`; `gated_lead` on `count` instead of `count + 1`; `B` = the smaller count;
   sideways flown along x; `steady_speed` = the commanded speed; action not divided by `max_speed_xy`;
   rest after one slow step; first `--data` only; `main` measuring at a fixed speed; stopping distance
   as path length; the cap not applied in `main`; diagonal without the `sqrt(2)` (action, limit or
   cap); `B` ignoring the diagonal count; the `ValueError` check missing.
3. Review fold (rev 2): the reference `scripts/braking.py` with this rule passes all 14 tests, and 38
   mutants (the rev-1 list, the rev-1 survivors and the new rule's) are all killed. On the real sets it
   gives `v90` 1.017, commanded 0.8 / 0.8 / 1.017 m/s, steady 0.794 / 0.794 / 1.011 m/s, counts 2 / 2 / 2,
   `B` = 2, required lead 3, gated lead 3 (stopping distances 0.150 / 0.149 / 0.157 m) — to be
   re-measured in T8 step 2, not assumed.

Commits: `Add failing braking tests`, `Add the braking measurement script`.

## T7 — `scripts/world_v2_table.py` (W5 table and shortlist)

Files (Qwen): `scripts/world_v2_table.py` (new). Tests (Claude): `tests/test_world_v2_table.py` (new).

### Interfaces

```python
SETS = ("val-sparse-v2", "val-challenge-v2")
def skill(forecast, horizon=10)                        # -> float or None
def read_matrix(root)                                  # -> list of rows, one per run directory
def aggregate(rows)                                    # -> list of rows, one per config
def shortlist(table)                                   # -> dict
def markdown(table, chosen)                            # -> str
def main(argv=None)
```

1. Layout: `ROOT/<name>/seed<s>/` with `training.json`, `forecast-val-sparse-v2/forecast.json`,
   `forecast-val-challenge-v2/forecast.json` and `forecast-val-mpc/forecast.json` (one `eval-world` over
   both `val-mpc` directories). `<name>` is a config (`mixed-400k`) or an arm (`mixed-400k-lead5`):
   a name matching `^(.+)-lead(\d+)$` has `config` = group 1 and `lead` = int(group 2), else `lead` is `None`.
2. `skill` = `1 − lidar_rmse / persistence_lidar_rmse` of `forecast["horizons"][str(horizon)]`; `None`
   if either is `None` or the persistence value is 0.
3. `read_matrix` returns, sorted by (name, seed), `{"name", "config", "lead", "seed",
   "skill": {set: value for set in SETS}, "brier":
   forecast_val_mpc["calibrated"]["one_step_collision_all_transitions"]["brier_score"], "positive_weight",
   "best_epoch" (training.json, `None` if absent), "train_transitions", "val_base_loss"}`.
   `val_base_loss` is `training["best_val_base_loss"]` when that key exists (a lead arm: the loss
   without the lead term) and `training["best_val_loss"]` otherwise; an arm's total is never read, so
   the column means the same thing in every row. A run directory missing one of
   the four files raises `FileNotFoundError` naming it. Directories not named `seed<digits>` are ignored.
   Files directly under `ROOT` and files inside a name directory (`braking.json`, `lead-baseline.json`,
   `ensemble.json`, `lead-time.json`) are ignored; seeds are sorted as integers.
4. `aggregate`: one row per name, in first-seen order: `{"name", "config", "lead", "seeds": [..],
   "skill": {set: {"mean", "min", "max"}}, "brier": {"mean", "min", "max"}, "positive_weights": [..],
   "val_base_loss": {"mean", "min", "max"}}`.
5. `shortlist(table)` reads skill, Brier and the positive weights only; **no loss enters any ranking or
   exclusion** (approval: no cross-arm choice uses a validation loss that includes the lead term, and
   the shortlist uses none at all). Candidates = rows with `lead is None` and `name != "mixed-200k"`. `best[set]` =
   highest candidate mean skill. A candidate is excluded when `best[set] − mean skill > 0.03` on either
   set. The rest are ranked by mean Brier ascending (ties by name). Returns `{"best_skill": {set:
   value}, "excluded": [{"name", "set", "skill", "below_best"}, ...]` (table order, one entry per failing
   set), `"ranked": [names], "shortlist": ranked[:2], "positive_weight_same": bool` (one distinct value
   over every run of every row), `"positive_weights": sorted distinct values}`.
6. `main`: `--root` (default `runs/world-v2-matrix`), `--output FILE.json` (required), `--markdown
   FILE.md`. Writes `{"table": aggregate rows, "shortlist": shortlist}`; the markdown table has one line
   per name with seed mean and range of both skills, of Brier and of `val_base_loss` (column header
   `val loss without lead term` in the first line; its numbers are printed with three decimals, e.g.
   `0.500`), and marks the shortlisted names.

### Tests (literal; Claude commits these red)

`tests/test_world_v2_table.py`:

```python
import importlib.util
import json
from pathlib import Path

import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


table_script = load("world_v2_table")
SETS = ("val-sparse-v2", "val-challenge-v2")


def write_run(root, name, seed, sparse, challenge, brier, weight=20.0, best_epoch=7, losses=(0.5,)):
    """losses is (best_val_loss,) for a plain run and (total, base, lead) for a lead arm."""
    run = root / name / f"seed{seed}"
    for label, value in (("val-sparse-v2", sparse), ("val-challenge-v2", challenge)):
        (run / f"forecast-{label}").mkdir(parents=True)
        (run / f"forecast-{label}/forecast.json").write_text(json.dumps(
            {"horizons": {"1": {"lidar_rmse": 0.5, "persistence_lidar_rmse": 1.0},
                          "10": {"lidar_rmse": 2.0 * (1 - value), "persistence_lidar_rmse": 2.0}}}))
    (run / "forecast-val-mpc").mkdir()
    (run / "forecast-val-mpc/forecast.json").write_text(json.dumps(
        {"one_step_collision_all_transitions": {"brier_score": 0.9},
         "calibrated": {"one_step_collision_all_transitions": {"brier_score": brier}}}))
    training = {"positive_weight": weight, "train_transitions": 400_000} | ({"best_epoch": best_epoch} if best_epoch else {})
    training["best_val_loss"] = losses[0]
    if len(losses) == 3:
        training |= {"best_val_base_loss": losses[1], "best_val_lead_loss": losses[2], "lead_steps": 5}
    (run / "training.json").write_text(json.dumps(training))


def row(name, sparse, challenge, brier, lead=None, weights=(20.0,), loss=0.5):
    return {"name": name, "config": name.split("-lead")[0], "lead": lead, "seeds": [0],
            "skill": {"val-sparse-v2": {"mean": sparse, "min": sparse, "max": sparse},
                      "val-challenge-v2": {"mean": challenge, "min": challenge, "max": challenge}},
            "brier": {"mean": brier, "min": brier, "max": brier}, "positive_weights": list(weights),
            "val_base_loss": {"mean": loss, "min": loss, "max": loss}}


def test_skill_literal():
    forecast = {"horizons": {"10": {"lidar_rmse": 1.5, "persistence_lidar_rmse": 2.0},
                             "5": {"lidar_rmse": 1.0, "persistence_lidar_rmse": 4.0},
                             "1": {"lidar_rmse": None, "persistence_lidar_rmse": 2.0},
                             "20": {"lidar_rmse": 1.0, "persistence_lidar_rmse": 0.0}}}
    assert table_script.skill(forecast) == pytest.approx(0.25)
    assert table_script.skill(forecast, 5) == pytest.approx(0.75)
    assert table_script.skill(forecast, 1) is None and table_script.skill(forecast, 20) is None


def test_read_matrix_and_aggregate(tmp_path):
    write_run(tmp_path, "mixed-400k", 0, 0.40, 0.30, 0.020)
    write_run(tmp_path, "mixed-400k", 1, 0.44, 0.34, 0.030)
    write_run(tmp_path, "mixed-400k", 2, 0.42, 0.32, 0.025, weight=18.5)
    write_run(tmp_path, "mixed-400k-lead10", 0, 0.41, 0.31, 0.021)
    write_run(tmp_path, "mixed-200k", 0, 0.50, 0.50, 0.010, best_epoch=None)
    (tmp_path / "mixed-400k/notes").mkdir()                          # not a seed directory
    (tmp_path / "braking.json").write_text("{}")                     # T8 writes files next to the name directories
    (tmp_path / "mixed-400k/ensemble.json").write_text("{}")
    rows = table_script.read_matrix(tmp_path)
    assert [(r["name"], r["seed"]) for r in rows] == [("mixed-200k", 0), ("mixed-400k", 0), ("mixed-400k", 1),
                                                      ("mixed-400k", 2), ("mixed-400k-lead10", 0)]
    assert set(rows[0]) == {"name", "config", "lead", "seed", "skill", "brier", "positive_weight", "best_epoch",
                            "train_transitions", "val_base_loss"}
    assert rows[1]["skill"] == {"val-sparse-v2": pytest.approx(0.40), "val-challenge-v2": pytest.approx(0.30)}
    assert rows[1]["brier"] == 0.020 and rows[1]["best_epoch"] == 7 and rows[0]["best_epoch"] is None
    assert [(r["config"], r["lead"]) for r in rows[3:]] == [("mixed-400k", None), ("mixed-400k", 10)]
    table = table_script.aggregate(rows)
    assert [r["name"] for r in table] == ["mixed-200k", "mixed-400k", "mixed-400k-lead10"]
    mixed = table[1]
    assert mixed["seeds"] == [0, 1, 2] and mixed["lead"] is None and mixed["positive_weights"] == [20.0, 20.0, 18.5]
    assert mixed["skill"]["val-sparse-v2"] == {"mean": pytest.approx(0.42), "min": pytest.approx(0.40), "max": pytest.approx(0.44)}
    assert mixed["skill"]["val-challenge-v2"]["mean"] == pytest.approx(0.32)
    assert mixed["brier"] == {"mean": pytest.approx(0.025), "min": 0.020, "max": 0.030}
    (tmp_path / "mixed-400k/seed1/forecast-val-mpc/forecast.json").unlink()
    with pytest.raises(FileNotFoundError, match="forecast-val-mpc"):
        table_script.read_matrix(tmp_path)


def test_shortlist_literal():
    table = [row("mixed-200k", 0.50, 0.50, 0.001),                   # never a candidate, never the best
             row("mixed-400k", 0.40, 0.42, 0.020),
             row("mixed+collision", 0.41, 0.385, 0.010),             # 0.035 below the best challenge skill
             row("mixed+mpc", 0.385, 0.40, 0.005),
             row("mixed+collision+mpc", 0.381, 0.391, 0.015),
             row("mixed-400k-lead5", 0.45, 0.45, 0.0001, lead=5)]    # an arm: never a candidate
    result = table_script.shortlist(table)
    assert result["best_skill"] == {"val-sparse-v2": 0.41, "val-challenge-v2": 0.42}
    assert [(e["name"], e["set"]) for e in result["excluded"]] == [("mixed+collision", "val-challenge-v2")]
    assert result["excluded"][0]["skill"] == 0.385 and result["excluded"][0]["below_best"] == pytest.approx(0.035)
    assert result["ranked"] == ["mixed+mpc", "mixed+collision+mpc", "mixed-400k"]
    assert result["shortlist"] == ["mixed+mpc", "mixed+collision+mpc"]
    assert result["positive_weight_same"] is True and result["positive_weights"] == [20.0]
    worse = table_script.shortlist(table[:4] + [row("mixed+collision+mpc", 0.379, 0.38, 0.015)])
    assert [(e["name"], e["set"]) for e in worse["excluded"]] == [("mixed+collision", "val-challenge-v2"),
                                                                  ("mixed+collision+mpc", "val-sparse-v2"),
                                                                  ("mixed+collision+mpc", "val-challenge-v2")]
    assert worse["shortlist"] == ["mixed+mpc", "mixed-400k"]
    tie = table_script.shortlist([row("b", 0.4, 0.4, 0.01), row("a", 0.4, 0.4, 0.01), row("c", 0.4, 0.4, 0.02, weights=(20.0, 12.5))])
    assert tie["ranked"] == ["a", "b", "c"] and tie["shortlist"] == ["a", "b"]
    assert tie["positive_weight_same"] is False and tie["positive_weights"] == [12.5, 20.0]
    assert table_script.shortlist([row("only", 0.4, 0.4, 0.01)])["shortlist"] == ["only"]


def test_main_writes_json_and_markdown(tmp_path):
    for seed in range(2):
        write_run(tmp_path / "matrix", "mixed-400k", seed, 0.40, 0.42, 0.020)
        write_run(tmp_path / "matrix", "mixed+mpc", seed, 0.39, 0.41, 0.005)
    assert table_script.main(["--root", str(tmp_path / "matrix"), "--output", str(tmp_path / "t.json"),
                              "--markdown", str(tmp_path / "t.md")]) == 0
    report = json.loads((tmp_path / "t.json").read_text())
    assert [r["name"] for r in report["table"]] == ["mixed+mpc", "mixed-400k"]
    assert report["shortlist"]["shortlist"] == ["mixed+mpc", "mixed-400k"]
    text = (tmp_path / "t.md").read_text()
    assert "mixed+mpc" in text and "mixed-400k" in text and text.count("\n|") >= 3


def test_exactly_003_below_is_kept():
    result = table_script.shortlist([row("a", 0.03, 0.4, 0.02), row("b", 0.0, 0.4, 0.01)])   # 0.03 - 0.0 == 0.03
    assert result["excluded"] == [] and result["ranked"] == ["b", "a"]


def test_positive_weights_cover_every_row():
    table = [row("mixed-400k", 0.4, 0.4, 0.02), row("mixed+mpc", 0.4, 0.4, 0.01),
             row("mixed-200k", 0.5, 0.5, 0.001, weights=(12.5,)), row("mixed-400k-lead5", 0.4, 0.4, 0.01, lead=5, weights=(7.0,))]
    result = table_script.shortlist(table)
    assert result["positive_weight_same"] is False and result["positive_weights"] == [7.0, 12.5, 20.0]


def test_read_matrix_numeric_seeds_stray_files_and_asymmetric_mean(tmp_path):
    for seed, sparse, brier in ((10, 0.45, 0.040), (2, 0.44, 0.012), (0, 0.40, 0.020)):
        write_run(tmp_path, "mixed-400k", seed, sparse, 0.30, brier)
    (tmp_path / "braking.json").write_text("{}")                     # T8 writes files next to the name directories
    (tmp_path / "mixed-400k/ensemble.json").write_text("{}")
    rows = table_script.read_matrix(tmp_path)
    assert [r["seed"] for r in rows] == [0, 2, 10]
    mixed = table_script.aggregate(rows)[0]
    assert mixed["seeds"] == [0, 2, 10]
    assert mixed["skill"]["val-sparse-v2"]["mean"] == pytest.approx(0.43)      # the median is 0.44
    assert mixed["brier"]["mean"] == pytest.approx(0.024)                      # the median is 0.020


def spread_row(name, sparse, challenge, brier):
    """sparse/challenge/brier are (mean, min, max)."""
    keys = ("mean", "min", "max")
    return {"name": name, "config": name, "lead": None, "seeds": [0, 1, 2],
            "skill": {"val-sparse-v2": dict(zip(keys, sparse)), "val-challenge-v2": dict(zip(keys, challenge))},
            "brier": dict(zip(keys, brier)), "positive_weights": [20.0] * 3,
            "val_base_loss": {"mean": 0.5, "min": 0.5, "max": 0.5}}


def test_the_seed_mean_decides_not_the_best_or_worst_seed():
    table = [spread_row("a", (0.40, 0.40, 0.40), (0.40, 0.40, 0.40), (0.020, 0.001, 0.030)),
             spread_row("b", (0.39, 0.30, 0.45), (0.39, 0.30, 0.45), (0.010, 0.009, 0.011))]
    result = table_script.shortlist(table)
    assert result["excluded"] == [] and result["ranked"] == ["b", "a"]


def test_markdown_marks_exactly_the_shortlisted_lines():
    table = [row("a", 0.4, 0.4, 0.03), row("b", 0.4, 0.4, 0.01), row("c", 0.4, 0.4, 0.02)]
    chosen = table_script.shortlist(table)
    assert chosen["shortlist"] == ["b", "c"]
    marked = table_script.markdown(table, chosen).splitlines()
    plain = table_script.markdown(table, dict(chosen, shortlist=[])).splitlines()
    assert len(marked) == len(plain)
    changed = [m for m, p in zip(marked, plain) if m != p]
    assert len(changed) == 2 and "| b " in changed[0] and "| c " in changed[1]


def test_an_arm_reports_the_loss_without_the_lead_term_and_no_loss_ranks(tmp_path):
    write_run(tmp_path, "mixed-400k", 0, 0.40, 0.30, 0.020, losses=(0.50,))
    write_run(tmp_path, "mixed-400k", 1, 0.40, 0.30, 0.020, losses=(0.56,))
    write_run(tmp_path, "mixed-400k-lead5", 0, 0.40, 0.30, 0.020, losses=(0.90, 0.48, 0.42))   # total, base, lead
    write_run(tmp_path, "mixed-400k-lead5", 1, 0.40, 0.30, 0.020, losses=(0.70, 0.52, 0.18))
    rows = table_script.read_matrix(tmp_path)
    assert [r["val_base_loss"] for r in rows] == [0.50, 0.56, 0.48, 0.52]      # never an arm's total (0.90, 0.70)
    table = table_script.aggregate(rows)
    assert table[0]["val_base_loss"] == {"mean": pytest.approx(0.53), "min": 0.50, "max": 0.56}
    assert table[1]["val_base_loss"] == {"mean": pytest.approx(0.50), "min": 0.48, "max": 0.52}
    text = table_script.markdown(table, table_script.shortlist(table))
    assert "val loss without lead term" in text.splitlines()[0]
    assert "0.500" in [line for line in text.splitlines() if "mixed-400k-lead5" in line][0]
    assert "0.800" not in text and "0.900" not in text and "0.700" not in text
    low, high = row("a", 0.4, 0.4, 0.02, loss=0.1), row("b", 0.4, 0.4, 0.01, loss=0.9)
    assert table_script.shortlist([low, high])["ranked"] == ["b", "a"]         # Brier ranks; the loss does not
    assert table_script.shortlist([row("a", 0.4, 0.4, 0.01, loss=0.9), row("b", 0.4, 0.4, 0.01, loss=0.1)])["ranked"] == ["a", "b"]
```

### Acceptance

1. `tests/test_world_v2_table.py` passes; full suite passes.
2. Known-bads: skill as `lidar_rmse / persistence`; horizon 1 or 20 read; Brier from the uncalibrated
   block; best skill including `mixed-200k` or an arm; `>= 0.03` excluding; exclusion on the sparse set
   only; ranking descending; lead arms ranked; shortlist of three; arm parsed as its own config name;
   `positive_weight_same` over candidates only; seeds sorted as strings; median instead of mean;
   exclusion on the worst seed; ranking on the best seed's Brier; markdown not marking the shortlist; a
   file under the root crashing `read_matrix`; `val_base_loss` read from `best_val_loss` for an arm (the
   total); `val_base_loss` as base + lead; ranking or tie-breaking on `val_base_loss`; the loss column
   missing from the markdown.

Commits: `Add failing world v2 table tests`, `Add the world v2 table and shortlist script`.

## T8 — Predictions, braking, baseline calibration and V-L baseline (Claude)

`VAL4="data/val-sparse-v2 data/val-challenge-v2 data/val-mpc-sparse data/val-mpc-challenge"`,
`M=runs/world-v2-matrix`. `.gitignore` gains `!runs/world-v2-matrix/`,
`runs/world-v2-matrix/**/*.log` and `runs/world-v2-matrix/**/*.png` before the first run.

1. **`predictions.md` part 1**, committed before any `calibrate` run: P1–P5 verbatim from spec §6 with the
   mapping above (P1 per scenario on the pooled two directories); the shortlist rule as `shortlist()`
   implements it; every V-L threshold from spec §4.2 (0.75, 0.40, the two bootstraps, +1 point and 5%,
   the 0.03 `AUC_1` guard), and the readings in the mapping table. It also holds, word for word:
   - "Range rule (frozen before any training, no tuned constant): score = −min over valid rays i of
     (r_i − v_i · k / 10), where r_i is the range of ray i at the conditioning step, v_i the component
     of the world velocity along ray i's world direction (positive toward the ray, not clamped) and k
     the lead in 10 Hz steps. It is `predicted_clearance` in `scripts/lead_time.py` and is not changed
     after this commit."
   - "The range rule is a stage E arm at gate 2: applied to the model's predicted LiDAR as a clearance
     cost and to the real observation as a hover trigger."
   - "If no arm beats the rule, the rule arm goes forward and the lead head is dropped." ("Beats the
     rule" is V-L pass 3 at the gated lead, as `lead_time.py` computes it.)
   - "In E1 the lead-head arm replaces the disagreement-weight run; the budget does not grow. The lead
     head gets its own calibration and its own hover threshold before it flies."
   - "W3 is judged on the all-transition one-step block only. Horizon 20 is reported and not judged (21
     positives); horizons 1, 5 and 10 hold no positive. After calibration, recall is read at the
     remapped threshold (`recall_at_risk_threshold`); a lower recall at 0.5 is expected."
   - "The total validation loss of a lead arm (with the lead term) is never compared across arms or
     configs; the loss without the lead term is reported, and it ranks nothing."
   Commit: `Pre-register stage W predictions`.
2. **Braking**: `braking.py --data data/mpc-train-challenge/train data/val-mpc-challenge/val --output
   $M/braking.json`. `v90`, the three directions' commanded and steady speeds, counts and stopping
   distances (forward, sideways, diagonal), `B`, the required lead and `L*` go to
   `results.md`. `gated_lead` of `None` stops W5-L and goes to the user. Review B's dry run measured
   B = 2 and a gated lead of 3 on the axes; at lead 3 the baseline's max-score AUC against early
   controls is already 0.78 (recall 0.27) and the per-ray range rule's is 0.94 (recall 0.63; rev 3 dry
   run; the rev-2 scalar rule had 0.90), so pass 3 (beating the rule) is the binding condition — a dry
   run, to be re-measured in step 4, not assumed.
3. **Baseline calibration** (smoke 5): `calibrate --world runs/world-matrix/mixed/seed<s>/world.pt --data
   $VAL4 --output $M/mixed-200k/seed<s>/world.pt` for s = 0, 1, 2, with `training.json` copied beside it.
   `eval-world` before and after on the two pooled scenario pairs (`--split val --max-windows 0`), on
   each v2 set and on both `val-mpc` (the three `forecast-*` directories T7 reads). P1 and P2 are marked
   in `predictions.md` with the numbers. W3 reading (every later `eval-world` table follows it): the
   verdict is read on `one_step_collision_all_transitions` only; after calibration the recall and
   precision quoted are `recall_at_risk_threshold` / `precision_at_risk_threshold` with
   `calibrated.risk_threshold` beside them, and `recall_at_0.5` is shown next to them with the note
   "expected to fall: the map lowers every probability"; horizon 20 is tabulated under "reported, not
   judged (21 positives)" and horizons 1, 5, 10 under "0 positives".
4. **V-L baseline**: T5 acceptance 2, then `lead_time.py --worlds $W --challenge data/val-mpc-challenge
   --sparse data/val-mpc-sparse --transfer data/val-challenge-v2 --leads 1 3 5 10 --gated-lead <L*>
   --output $M/lead-baseline.json`. This is where the rule's numbers are fixed: it runs before T9 and
   T10, and `predicted_clearance` / `rule_scores` are not edited afterwards (a later change to either
   needs the user). Expected from the rev 3 dry run on seed 0, to be replaced by this run's numbers:
   rule `AUC_early` 0.998 / 0.943 / 0.812 / 0.694 at leads 1 / 3 / 5 / 10 against the baseline head's
   0.877 / 0.783 / 0.646 / 0.553.
5. **`predictions.md` part 2**, committed before any training: the baseline's numbers under the protocol
   (per lead: both AUCs with counts, recall, threshold, false-alarm rates; sparse window and episode
   alarm rates; the transfer AUCs; the rule's numbers), `B`, the required lead and `L*`. Commit:
   `Record the lead-time baseline and the required lead`.

## T9 — W2: rollout 5 vs 10 (Claude; optional in the spec, kept)

**First to cut** (approved): if time runs short, these six runs are dropped before anything in T10;
W5 then uses `--rollout-steps 5` and `results.md` says "W2 not run".

The phase 02 mixed command (data directories and caps read from
`runs/world-matrix/mixed/seed0/training.json`, not from memory) with `--val-data $VAL4 --patience 8
--epochs 100`, `--rollout-steps 5` and `10`, seeds 0–2, into `$M/w2-rollout<r>/seed<s>`; six runs in
parallel. Each is calibrated on `$VAL4` and evaluated like T8 step 3. Rule (TL W2): W5 uses 10 only if its
seed-mean 10-step LiDAR skill on both v2 sets and its seed-mean calibrated Brier on `val-mpc` are each at
least as good as 5's; otherwise 5. The table and the decision go to `results.md` before T10 starts. The
`w2-*` directories are moved out of `$M` (to `runs/world-v2-w2/`, ignored) before T11 so `read_matrix`
does not rank them.

## T10 — Timing run and the W5 / W5-L training runs (Claude)

1. Timing: `mixed-400k` seed 0 for 3 epochs (`--epochs 3`, into `/tmp`); seconds per epoch × 100 × 36 / 24
   cores is the worst-case wall time, and the phase 02 best epochs (54–59) give the expected one. Both
   go to `results.md`. Over 2 hours expected: stop and ask, proposing TL's drop order.
2. Configs (`--val-data $VAL4 --patience 8 --epochs 100 --rollout-steps <T9>`; a cap of 0 is "all"):

   | Name | `--data` | `--train-transitions` |
   |---|---|---|
   | `mixed-400k` | `flights-local flights-challenge` | `0 0` |
   | `mixed+collision` | + `train-collision-sparse train-collision-challenge` | `150000 150000 0 0` |
   | `mixed+mpc` | + `mpc-train-sparse mpc-train-challenge` | `150000 150000 0 0` |
   | `mixed+collision+mpc` | + all four new sets | `100000 100000 0 0 0 0` |

   Each for seeds 0–2 into `$M/<name>/seed<s>`, and again with `--lead-steps 5` and `--lead-steps 10` into
   `$M/<name>-lead<k>/seed<s>`: 36 runs, launched from one script with at most 24 at a time, each with
   its own log file. Actual sizes are read back from `training.json` (TL: a short set is topped up and
   the sizes recorded).
3. After the batch: every `training.json` exists, no log holds `Nonfinite`, `positive_weight` and
   `lead_positive_weight` per run are tabulated (spec: configs are comparable on validation loss only if
   the weight is the same), `best_epoch == 100` anywhere is reported as "cap reached". For a lead arm
   the loss tabulated is `best_val_base_loss` with `best_val_lead_loss` in its own column;
   `best_val_loss` of a lead arm (the total) is never put beside another run's loss.

Commits: `Add W5 training runs` (checkpoints and `training.json`; logs ignored).

## T11 — Calibration, tables, shortlist, V-L verdicts, review gate 2 (Claude)

1. `calibrate` every W5 and W5-L checkpoint on `$VAL4` in place of its uncalibrated file name
   (`world.pt` → `world-cal.pt`; the table and every later step read `world-cal.pt`). A refusal
   (`a <= 0`) is a result: reported, and that config is not a candidate. For a lead arm this fits the
   **one-step head only**; the lead head stays uncalibrated in stage W (V-L uses ranks and a
   percentile threshold, so it needs no fit) and gets its own fit in stage E (step 7).
2. `eval-world --split val --max-windows 0` per run into `forecast-val-sparse-v2`,
   `forecast-val-challenge-v2`, `forecast-val-mpc`; `world_v2_table.py` → table and shortlist. P3–P5
   marked in `predictions.md`. W3 is read as in T8 step 3: all-transition one-step block only, recall
   and precision at `calibrated.risk_threshold` beside the values at 0.5 (a lower recall at 0.5 after
   calibration is expected and is not a finding), horizon 20 reported and not judged. The table's
   `val loss without lead term` column is quoted as it is and decides nothing.
3. `calibrate --ensemble` (the three seeds) on the two `val-mpc` directories for each shortlisted config
   → `$M/<name>/ensemble.json`.
4. V-L per arm (8 arms): `lead_time.py --worlds <arm seeds> --compare <same config, one-step, seeds>
   --baseline-json $M/lead-baseline.json --leads 1 3 5 10 --gated-lead <L*> ...` → `$M/<name>-lead<k>/lead-time.json`.
   The verdict table (four pass conditions, the guard, AUC against no-crash controls with its counts,
   transfer AUCs) goes to `results.md`.
5. Figures: 2 (reliability before/after for the baseline and the top shortlisted config) and 3 (10-step
   skill and calibrated Brier per config with seed ranges). `crash_risk.png` is figure 1; one slot is
   left for E1.
6. **Test sets, read once**, after the shortlist is committed: every config on `test-sparse-v2`,
   `test-challenge-v2`, `test-mpc-*` (and `test-collision-*` separately, as a stress test) with
   `eval-world --split test`; `lead_time.py --split test` on `test-mpc-*` for the arms and the baseline.
   The W3 reading of step 2 applies unchanged (horizon 20 reported, not judged).
7. **Review gate 2** in `results.md`: the shortlist; whether any arm passed V-L; the closed-loop
   predictions to pre-register; and the stage E arms, which are fixed as follows (approval):
   - **Rule arm**: the range rule (`predicted_clearance`, unchanged) is an E1 arm, applied to the
     model's predicted LiDAR as a clearance cost and to the real observation as a hover trigger.
   - **Lead-head arm**, only if an arm passed V-L pass 3 (beat the rule): it takes the place of the
     disagreement-weight run in E1; E1's 600 episodes do not grow. **If no arm beat the rule, the rule
     arm goes forward and the lead head is dropped** (no lead-head arm; the freed run is not refilled
     without the user).
   - Open for the user at this gate: how the lead-head arm flies (alarm → hover on the maximum over
     the rollout, or another form), the clearance cost's weight, and the rule's hover trigger level.
   What the stage E plan must then contain before a lead head flies, as TDD'd tasks (`calibrate`
   reads only the one-step head, so none of this exists after stage W): (a) a Platt fit of the lead
   head: lead logits against `lead_labels(collisions, k)` on `$VAL4`, stored under its own keys
   (`lead_a`, `lead_b`), refused when `lead_a <= 0`; (b) its own hover threshold
   (`lead_risk_threshold`), chosen on the two `val-mpc` directories by a rule written into
   `predictions.md` before it is computed, never the one-step `risk_threshold`; (c) planner latency
   re-measured with the lead head read in the planner (3 members, same protocol as T2 acceptance 3;
   61 ms p95 was without it), p95 limit 100 ms, before any E1 flight.
   **STOP for the user.** Stage E's plan is written after their answer.

Commits: `Add calibrated checkpoints and the W5 table`, `Record the shortlist`, `Record test-set results and gate 2`.

## T12 — Gates, smokes, docs, merge, handoff (Claude)

1. Gates after the last code change: full `$PY -m pytest -q`; `dreamnav smoke --output /tmp/p04w-smoke`;
   G2 (both scenarios); G3 (training and forecast); G5 (`check_ranges.py data --retired data/flights`);
   G6 (`git check-ignore` on one `.npz`; `git status --porcelain -- data runs` shows only intended files).
2. Smokes (spec §10), real WSL runs recorded in `results.md` with what was seen: (5) is T8 step 3; (6) one
   `mpc` episode per scenario with a calibrated checkpoint, and one with a 3-checkpoint ensemble and its
   `--ensemble-config`, `--split train --layout-offset 900500`, latency recorded. A fix found here is
   TDD'd, committed at once and the smoke rerun.
3. README: `calibrate` (both forms), `--uncalibrated`, `--ensemble-config`, `--disagreement-weight`,
   several `--world`, `--patience`, `--lead-steps`, the new `eval-world` options and keys, the three
   scripts. `results.md`: a "Stage W" section. The stage D replay numbers the spec promised to
   `results.md` are recorded there with `crash_risk.png`.
4. Merge `wm/phase-04` into local `main` (no push). Update the phase memory and the continuation note
   (the note and `stage-w-design.md` are deleted only when stage E has shipped).
