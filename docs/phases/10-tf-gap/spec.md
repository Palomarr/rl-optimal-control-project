# Phase 10 — close the transformer–GRU gap: spec (rev 2, 2026-12-02)

**Approved by the user 2026-12-02 (rev 2, `2e9b854`).** Answers: Q1 fly arm E anyway, labelled a
non-deployable upper bound if E0 fails; Q2 keep arm S; Q3 optimizer changes stay out (§10). Branch `yikai-tf-gap` from local main 4cda808. Never push. Rev 2 folds the adversarial review (§9).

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

Seeds 1 < 0 < 2 < {3, 4} in both spans, and seed 5 is above seed 2 in p08 (123 > 115) but below it in
p09 (110 < 114); on 75-course spans seed 1 was 25 (phase 06) and 29 (phase 07)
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
ensemble is expected at **p95 ≈ 98–105 ms**: 3 × 32.8 = 98.4 ms, and phase 04 Smoke 6 scaled the GRU
3.0–3.1× from one member (≈ 20.6 → 62.7–63.4 ms), giving 98–102 ms; contention spikes have reached
154 ms p95 on this machine (p06 §5, `tf-large-seed2-B`). So gate E0 is expected to sit on the 100 ms line. `scripts/bench_planner.py` `main` benches one `--world` at a time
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
**E-b = {3, 4, 5}** (mostly good as singles), **E-c = {6, 7, 8}** (fresh, unscreened). Each gets its
`ensemble.json` from `calibrate --ensemble` on its members' `world-cal.pt` and the same four val
directories. No change to `CEMPlanner` scoring.
- **Gate E0 (latency, before any E flight):** `bench_planner.py` gains `--ensemble-config PATH`; when it
  is given, the `--world` entries are the ensemble's members (at least 2 required, else exit non-zero) and
  one planner is benched over all of them; without it, behaviour is unchanged (one row per `--world`).
  E-a, 300 steps, one thread. p95 ≤ 100 ms → deployable; > 100 ms → arm E still
  flies (outcomes are unaffected) but every E result is labelled "not deployable at 10 Hz" (open question
  Q1 in §10).
- **Early read E1 (recorded, not a gate; spent span 1370000–1370074, 75 courses):** fly E-a once and
  record whether E-a successes ≥ 52 (its members' phase 07 mean 44.3 on this span + 8, the full 16-of-150
  margin scaled to 75 courses). Whatever the result, E-a, E-b and E-c all fly the fresh span; if E-a
  misses 52, T1 is still scored on its fresh flight (and is then expected to fail).

### 3.4 Arm S — closed-loop seed screen (secondary)
Each of seeds 6–11 flies the spent span 1370000–1370074 once (single model). **S-sel** = the three with
most screen successes (ties: fewer collisions, then lower seed); **S-rest** = the other three. All six
fly the fresh span, so the screen's predictive value is measured, not assumed.
- **Gate S0:** if the screen's success span over seeds 6–11 is < 10, the selection is declared
  uninformative and T4 and T5 are "not testable" (arm S still reported).
- Seeds 6–8 fly the fresh span as singles even if arm S is dropped (Q2): T3 needs E-c's member singles.

### 3.5 Control G-E (descriptive)
GRU 3-member ensemble {0, 1, 2} with its own `calibrate --ensemble`, so "ensembling helps the transformer"
can be told apart from "ensembling helps any model".

### 3.6 Fresh span and flights (1400000–1400149, `--layout-offset 400000`)
Register in `data/planned-ranges.json` and the seed-range docs before any training. Shared baseline on this
one span: `gru-B` s0–2 (3), `tf-small` s0–5 (6), `tf-small` s6–11 (6; s6–8 only if arm S is dropped),
E-a / E-b / E-c (3, always), G-E (1). 19 flights (16 without arm S), four at a time.

Every flight reports successes, collisions, timeouts and fallback reasons (`fallbacks_risk`,
`fallbacks_no_valid`, `fallbacks_non_finite` from `episodes.csv`), pre-registered as reported columns.
For ensembles, `CEMPlanner.last_predictions` (and so any logged forecast) comes from member 0 only
(`_rollout` returns `predictions[0]`); scores and risks are member means.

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

## 4. Pre-registered predictions (`docs/phases/04-data-and-world-model/predictions.md` Part 19, committed before seeds 6–11 train or any flight)

Rule v2 / v1 and the cross-lineage rule as in phase 08 §4 (`scripts/phase08_rules.py`).

**The gap is measured in successes, everywhere in this phase:** gap = `gru-B` mean successes − arm mean
successes (of 150; positive = the arm is behind). `scripts/phase08_rules.py` `cross_pairings()["gap"]`
has the **opposite sign** (arm mean − base mean, `exact_gap`); any phase 10 scorer that reuses it must
negate it, and must assert the sign on a fixture before use.

**Gap closed** (an arm with k flights against `gru-B` s0–2, 3k pairings, exact McNemar on success): gap
≤ 8 **and** at most k of the 3k pairings are significant against the arm (one third).
Pre-registered scorer fixtures: known-bad — phase 08 `tf-small` s0–5 vs phase 08 `gru-B` (gap 26.3) must
score "not closed"; known-good — phase 08 `tf-small` s3–5 vs phase 08 `gru-B` (gap −0.3, E-b-like) must
score "closed". If the known-good fixture does not score "closed" on its pairing count, the rule is revised
before Part 19 is committed, not after.

- **T0 (testability):** gap(`tf-small` s0–5) ≥ 16 on 1400000–1400149. If not, T2 and T5 are "not
  testable" (there is no gap to close on this span).
- **T1 (E-a rescues bad seeds, confirmatory):** E-a successes ≥ mean(`tf-small` s0, s1, s2) + 16, and
  E-a is significant *for E-a* in its paired test against `tf-small` s0 and, separately, against s1.
- **T2 (arm E closes the gap, confirmatory):** E-a is "gap closed" (k = 1) **and** E-c is "gap closed"
  (k = 1), each on its own. E-b is descriptive only: its members already close the gap as single models
  (p08 s3–5 gap −0.3), so E-b closing it would not show anything about ensembling.
- **T3 (spread vs a null, confirmatory):** for each ensemble, the null prediction is its members' mean
  single-model fresh-span successes (E-a: s0–2, E-b: s3–5, E-c: s6–8, all flown as singles on this span).
  T3 holds iff (max − min over the actual E-a, E-b, E-c successes) ≤ ½ × (max − min over the three
  member-mean predictions). *Split bias:* E-a and E-b were split by known quality, so the null range is
  inflated by design and T3 is easier to pass than with a random split; this is stated, not corrected.
- **T4 (screen predicts, confirmatory):** Spearman ρ(screen successes, fresh successes) over seeds 6–11
  ≥ 29/35 ≈ 0.8286, exact (one-sided p = 0.029 < 0.05 at n = 6; corrected from 0.83 with user approval 2026-12-02); ties get average ranks. "Not testable" if S0 fails. ρ is also
  reported descriptively in every case.
- **T5 (arm S closes the gap, confirmatory):** S-sel (k = 3) is "gap closed", and S-sel mean successes
  ≥ S-rest mean + 16.
- **T6 (descriptive, no direction):** G-E vs `gru-B` singles (cross-lineage rule); E-b vs `gru-B`; arm E
  vs G-E gap; `tf-small` s6–11 vs s0–5 success distribution; collisions, timeouts and fallback reasons per
  flight.

Compound verdicts take three values — **true / false / not testable**:
"Ensembling closes the gap" = not testable if T0 fails; else true iff T1 ∧ T2, false otherwise.
"Screening closes the gap" = not testable if T0 fails or S0 fails; else true iff T4 ∧ T5, false otherwise.
E0 and S0 are gates; E1 is a recorded early read; none is a prediction.

## 5. Acceptance and gates
Full pytest green (count at 4cda808 recorded in T0) + new tests, including multi-member
`TransformerWorldModel` tests through `CEMPlanner`: (i) after `observe_transition` for more than 32 steps
(past `context`), each member's hidden state equals that member's state when observed alone, so hidden
states stay separate; (ii) a 2-member list's `_rollout` scores differ from each member's single-model
scores on the same candidates; (iii) those 2-member scores equal the mean of the two single-member scores
(`torch.allclose`, atol 1e-6).
`git diff 4cda808 -- dreamnav/` empty unless that test exposes a defect (then confined to `planner.py` /
`model.py`, recorded). `scripts/bench_planner.py`: without `--ensemble-config` the code path is unchanged (one row per
`--world`); with it, fewer than 2 `--world` entries exits non-zero. Golden flights (GRU, `tf-small` s0, five courses 1950000–1950004)
byte-identical. Port-guard clean. Scorer `--selftest` with a known-good and a known-bad fixture per T.

## 6. Compute
Training 6 × ≈ 10–12 min in parallel (≈ 15 min; 3 seeds if arm S is dropped); calibrate 17 s each + 4
ensemble thresholds. Screen: 7 flights on 75 courses (6 singles ≈ 7 min each, E-a ≈ 20 min; E-a only if
arm S is dropped). Fresh: 15 singles ≈ 13 min each and 4 ensembles ≈ 40 min each (12 singles without arm
S), four at a time ≈ 2.5 h (≈ 2.2 h without S). All in WSL as phases 08/09.

## 7. Live-smoke checklist (real WSL)
1. `calibrate --ensemble` on E-a writes `ensemble.json` with 3 members and a threshold in (0, 1).
2. `bench_planner.py --ensemble-config <E-a>/ensemble.json --world <s0> <s1> <s2>` reports one p95 row;
   the same call with one `--world` exits non-zero; without the flag, `tf-small` s0 alone matches the
   stored phase 06 row within run-to-run noise.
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

## 9. Review fold (rev 2)
Adversarial review, 13 findings, all folded:

| # | Finding | Fold |
|---|---|---|
| M1 | Gap sign ambiguous; phase 08 `cross_pairings` gap is arm − base | Gap defined in successes (GRU − arm) everywhere, T0 ≥ 16; sign inversion stated; known-bad/known-good scorer fixtures pre-registered (§4) |
| M2 | E1 drop rule could discard the primary arm on 75 spent courses | E1 is a recorded early read; E-a, E-b, E-c always fly; T1 scored on E-a regardless (§3.3) |
| M3 | T2 pooled E-b, whose members already close the gap | T2 = E-a and E-c each close it; E-b descriptive with the reason (§4) |
| M4 | T3 had no null; ensembles of good seeds are trivially tight | T3 compares against member-mean single predictions; seeds 6–8 always fly as singles; split bias noted (§3.4, §4) |
| M5 | ρ ≥ 0.6 at n = 6 is not significant | ρ ≥ 0.83 (one-sided p < 0.05), average ranks for ties, not testable if S0 fails, ρ reported (§4) |
| M6 | Latency estimate too loose | 98–105 ms stated with sources in §2; Q1 asked at spec approval |
| m7 | "One-member list bit-identical" test cannot fail | Replaced by separate hidden states past context 32, 2-member ≠ each member, mean equality atol 1e-6 (§5) |
| m8 | bench_planner ensemble CLI unspecified | `--ensemble-config`: `--world` entries are members, ≥ 2 required (§3.3, §5, §7) |
| m9 | Ordering sentence wrong (p09 s5 110 < s2 114); E-b called known-good | Sentence corrected; E-b "mostly good" (§2, §3.3) |
| m10 | E1 margin wording said "half" | 8 is the full 16/150 margin scaled to 75 (§3.3) |
| m11 | Compound verdicts were two-valued | true / false / not testable (§4) |
| m12 | Outcome types and fallbacks not pre-registered; forecasts' source unclear | Collisions, timeouts, fallback reasons reported per flight; `last_predictions` from member 0 noted (§3.6) |
| m13 | Part 19 path missing; "significant for against" | Path named in §4 heading; T1 wording fixed |

## 10. Open questions for the user
- Q1 (asked at spec approval; E0 is expected near the line, §2): if E0 fails (p95 > 100 ms), fly arm E anyway as a non-deployable upper bound (default above), or drop
  it?
  **Answer (2026-12-02): fly anyway; every E result is labelled an upper bound that is not deployable at
  10 Hz if E0 fails.**
- Q2: keep arm S (6 new seeds + 7 screen flights), or run arm E only (seeds 6–8 still trained and flown
  as singles for T3)?
  **Answer (2026-12-02): keep arm S.**
- Q3: confirm optimizer recipe changes (AdamW, warmup, cosine, weight decay, dropout) stay set aside (§3.8).
  **Answer (2026-12-02): yes, optimizer changes stay out.**

**Correction (approved by the user 2026-12-02 at plan approval, applied to §4):** T4's threshold
"ρ ≥ 0.83" would become ρ ≥ 29/35 (0.8286), the exact one-sided 5 % critical value at n = 6 (p = 0.029),
decided in exact arithmetic. With n = 6 and no ties no ρ lies between 29/35 and 0.83, so the change only
admits ρ = 29/35 exactly (Σd² = 6). §4 now reads ρ ≥ 29/35.
