# Phase 09 — pcal fix: keep the collision cut, lose the timeouts: spec (rev 2, 2026-12-01)

**Approved by the user 2026-12-01 (rev 2).**

Branch `yikai-pcal-fix` from local main bf69669. Never push. Rev 2 folds the adversarial review (§9).

## 1. Question

pcal (`tf-small` with Platt (a, b, threshold) refitted on imagined planner-regime logits) cuts
collisions at 6/6 seeds vs `tf-small`, but times out (26/5/35/3/3/17 of 150 at seeds 0–5,
span 1380000–1380149) where every non-pcal arm-B flight had ≤ 2. Can a change confined to how
collision logits become plan score fix the timeouts while keeping the collision cut?

## 2. Evidence (opened this session)

- `dreamnav/planner.py` `CEMPlanner._member_rollout` (0-based loop `for k in range(horizon)`):
  `risk = collision_probability(logits, a, b)` (= `sigmoid(a*z + b)`, `dreamnav/model.py`);
  `reward = progress_weight*progress − collision_weight*risk − … − time_cost`;
  `score += discount^k * survival * reward` (+ goal bonus); `survival *= (1−risk)*(~arrived)`.
  Fallback in `act`: hover if `risks[winner, 0] > risk_threshold`.
- `EnvConfig` (`dreamnav/config.py`): progress 5.0, collision 20.0, time_cost 0.01, goal_bonus 5.0. It is
  also the env reward; `evaluate.validate_config` rejects any mismatch except scenario/waypoints/max_steps.
- pcal (a, b) seeds 0/1/2: 0.418/−1.130, 0.433/−1.081, 0.425/−0.821; teacher 0.806/−2.783, 0.856/−2.964,
  0.765/−2.476 (calibrate logs). Phase 08 M-risk: pcal label-0 median risk 7.5e-3–7.8e-3 vs teacher
  3e-5–6e-5; stage M: fallback share in pcal timeouts 0.0, near-hover 0.015 (spent span, exploratory).
- **Sampling skew in the pcal fit** (`dreamnav/planner_regime.py:anchors`): regular anchors every 5 steps
  (each transition in ≈ 2 records), plus for every leg ending in a collision, 10 `collision_end` anchors
  t = end−10…end−1, all containing the collision transition. Positives are thus over-represented ≈ 4–5×
  relative to negatives (2,282 positives of 64,338 vs 282 in the teacher's one-step set). A class-balance
  shift moves the Platt intercept by ≈ log(4.5) ≈ 1.5; observed pcal b − teacher b = 1.65/1.88/1.66.
- **Mechanism, restated.** A uniform risk floor cannot change which candidate wins (it subtracts the same
  amount from every candidate). What can is the *difference* in risk between candidates,
  dp/dz = a·p(1−p): at the label-0 median ≈ 0.418·7.8e-3 ≈ 3.2e-3 for pcal vs ≈ 3.9e-5 for the teacher
  (≈ 80×). A raised intercept puts safe steps on a steeper part of the sigmoid, so small logit
  differences between fast and slow plans now carry score — plausibly favouring slow plans.
  This is a hypothesis, tested below, not established.
- Threshold rule (`dreamnav/calibrate.py:calibrate`): `threshold = sigmoid(a·logit(0.85) + b)`, no data.

## 3. Scope

### 3.1 Fixed set-up
Controller `mpc+subgoal`, `--split val --episodes 150 --seed 0 --stop-table runs/phase05/stopping-table.json
--step-log`; model weights unchanged (`tf-small` seeds 0–5 from phases 06/08); horizon 10. No training.

### 3.2 Arm R — de-skewed planner Platt (`tf-small-pcalr`), primary
- `fit_platt(logits, labels, weight=None)`: optional per-row weights in the BCE (None = byte-identical).
- `imagined_logits` additionally returns, per row, the (episode index, absolute transition index t+i).
  Weight = 1 / (number of rows sharing that pair), so each real transition carries total weight 1.
- `calibrate --regime planner --dedupe` writes the usual `collision_a`, `collision_b`, `risk_threshold`
  keys (no planner/evaluate change). Same fit data as pcal.
- **Gate R0 (before any arm-R flight), every seed 0–5:** on the fit data, label-0 median of a·p(1−p) under
  arm R ≤ 1/3 of pcal's. Failing seeds → arm R dropped entirely, recorded.
- **Descriptive (no gate):** per seed, b_R − b_pcal vs −log(oversampling ratio); a regular-anchors-only
  fit (a, b); per-step k (0-based) n, positives and AUC of the imagined logits (tests "loses
  discrimination with k" for a possible later per-step arm).

### 3.3 Arm W — planner-only collision weight on pcal (`tf-small-pcalw`)
- `MPCConfig.collision_weight` (default None → `EnvConfig.collision_weight`), CLI `--collision-weight`,
  read only in `_member_rollout`'s penalty term. Survival product unchanged. Env reward and
  `validate_config` untouched.
- Survival still prices risk at ≈ Δr·(future progress + goal bonus), so the effective weight cannot drop
  far below ≈ 5 and weight → 0 is not reckless.
- **Selection stage W0 (exploratory, spent span 1370000–1370074, pcal seeds 0–2):** weights {10, 5, 2.5};
  9 flights; the weight-20 reference is the phase 07 pcal flights on that span (18/3/18 timeouts).
  Rule: among weights whose total collisions over the 3 seeds ≤ 1.5 × pcal's, pick the one with the
  fewest total timeouts; ties → larger weight. None qualifies → arm W dropped, recorded.

### 3.4 Span registration and confirmatory flights (fresh span 1390000–1390149, `--layout-offset 390000`)
Register the span in `data/planned-ranges.json` and seed-ranges docs (as phase 08 `register_ranges.py`).
On that span, shared baseline: `gru-B` seeds 0–2, `tf-small` 0–5, `tf-small-pcal` 0–5, arm R 0–5
(if R0 passes), arm W 0–5 (if W0 picks). ≤ 27 flights. `fly.sh` gets new NAME cases and OFFSET.

### 3.5 Disclosed narrowings
- Arm R is fitted on the same val data as pcal; flights are on fresh courses.
- W0 tunes on spent courses; the weight is then frozen.
- Six seeds; GRU baseline 3 seeds.
- Arm W scales only the penalty, not survival.
- R and W are not combined.

### 3.6 Set-aside ledger
Per-step Platt (arm K of rev 1: inherits the same skew; its AUC evidence is gathered descriptively here);
teacher-floor blend; isotonic; retraining; ensembles; `EnvConfig` defaults; horizon changes; R+W combined;
transformer-vs-GRU gap (phase 10).

## 4. Pre-registered predictions (`predictions.md` Part 18, committed before W0 or any evidence flight)

For each surviving arm X, same seed, on 1390000–1390149:
- **P1 (timeouts fixed, paired):** ΣX timeouts ≤ 0.5 × Σpcal timeouts over seeds 0–5, and X timeouts ≤ 5
  at ≥ 5/6 seeds. Testable only if pcal has ≥ 10 timeouts at ≥ 3 seeds on this span; otherwise P1 is
  reported "not testable" (and the phase cannot claim a fix).
- **P2 (collision cut kept):** X collisions < `tf-small` collisions at ≥ 5/6 seeds, and
  ΣX collisions ≤ 1.5 × Σpcal collisions.
- **P3 (success not worse than pcal):** no seed with a significant McNemar result against X vs pcal, and
  mean X failures ≤ mean pcal failures + 5.
- **P4 (vs tf-small):** rule v2 (phase 08 §4) X vs `tf-small`: "improvement".
- **P5 (descriptive):** rule v1 cross-lineage X vs `gru-B`; no directional prediction.
X "fixes pcal" iff P1 ∧ P2 ∧ P3. R0 and W0 are gates, not predictions.

## 5. Acceptance and gates
Full pytest (was 639) green + new tests; `git diff bf69669 -- dreamnav/` touches only `calibrate.py`
(`fit_platt`, `calibrate`), `planner_regime.py` (`imagined_logits`), `config.py` (`MPCConfig`),
`planner.py` (`_member_rollout`), `cli.py` (`planner_args`, calibrate args) and whatever `evaluate.py`
needs to pass `collision_weight` through; golden flight compare byte-identical with no new flags;
port-guard clean; scorer `--selftest` on known-good and known-bad fixtures.

## 6. Compute
R fits 6 × ~90 s (+6 regular-only fits); W0 9 flights × ~11 min; confirmatory ≤ 27 flights, four at a
time ≈ 2 h.

## 7. Live-smoke checklist (real WSL)
1. `calibrate --regime planner --dedupe` on seed 0: writes a checkpoint; b moves down vs pcal; one
   `SMOKE=1` flight (1950000–1950004) with it completes; episodes.csv `fallbacks_risk` reported.
2. `SMOKE=1` flight with `--collision-weight 5`: the stored env_config/manifest equals the weight-20 run's
   (collision_weight 20); the planner config records 5.
3. Golden flight: pcal seed 0 with no new flags matches the phase 08 smoke byte-for-byte.
4. Scorer on 1390000–1390149 refuses without the Part 18 commit.

## 8. Risks
- If pcal's collision cut comes from the elevated early-step risk itself, de-skewing may remove the cut
  along with the timeouts; P2 catches it.
- Lower weight may restore collisions; W0 rule and P2 guard it.
- pcal may time out less on the new span (it had ≤ 5 at 3/6 seeds before); P1's testability clause.
- Arm R's threshold moves with b; the fallback-rate change is described, not predicted.

## 9. Review fold (rev 2)
Adversarial review, 13 findings, all accepted: (1, blocker) sampling skew → arm R added as primary;
(2) mechanism restated via a·p(1−p), gate on it; (3) 0-based indexing stated — moot after K set aside;
(4) touched symbols listed; (5) P3 made failable; (6) P1 paired + testability clause; (7) W0 rule uses
collisions, excludes 20, citation fixed to phase 07; (8) survival floor on W noted; (9) per-k positives
corrected — per-k n/positives/AUC reported; (10) threshold rule stated; (11) smokes rewritten to checkable
columns; (12) span registration step and all-seed gate; (13) collision-cut risk added.
