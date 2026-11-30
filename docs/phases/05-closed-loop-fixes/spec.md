# Phase 05 — closed-loop collision fixes: spec (rev 2, 2026-11-28)

**Approved by the user 2026-11-29**, including the commanded-closing-speed extension of amendment 3 (§3.2
step 3).

Branch `yikai-closed-loop-fixes` off local `main` `55e7a21` (phase 04 stage W merged). Pushed to the fork
remote `yikai` only. This phase is the closed-loop half that phase 04's spec called stage E. Its decisions are
phase 04 gate 2 as decided by the user on 2026-11-28 (approval amendments 1–5, `Project/.claude/stage-w-approval.md`;
evidence in `docs/phases/04-data-and-world-model/results.md` "Review gate 2").

Rev 2 folds two adversarial reviews of rev 1 (13 + 19 findings). Both confirmed that the course ids are free
and generable (prescan: 75/75, `failed []`), and that obs units, frames and `goal_changed` are as the code says.
Changes:
- B's observation feed, subgoal frame and wiring (§3.1, task 3).
- The veto becomes an exact cone projection that fires on commanded closing speed (§3.2). The rev 1
  sequential pass invented vertical motion.
- Every arm logs a shadow rule firing (§2.1).
- The lead calibration goes to a new file (task 6).
- D0 now has positive windows and a label horizon matched to the alarm (§4).
- Predictions are recast for the power available, and the model behind the baseline is disclosed (§4).
- The range row is made concrete (§2.1), all arms are paired with each other (task 3), the stopping table is
  defined, and a LiDAR blind-zone check is added (task 0).

## 1. Question

MPC on challenge courses reaches a wall, loiters within 0.3 m of it and crashes. In the rule probe, 45 of 50
courses crashed without the rule and 48 of 50 with it. The phase asks which of three fixes changes
closed-loop outcomes on the same courses, compared with plain MPC:

- **B. Route subgoals.** The planner steers to a point on the course's stored A* path instead of the waypoint.
  This arm uses the map, and it is labelled that way.
- **C. Velocity veto.** Per LiDAR ray, the commanded velocity component toward a surface is removed inside a
  keep-out distance that grows with the closing speed.
- **D. Lead alarm gating the veto.** C acts only while the world model's calibrated lead-5 alarm is above a
  threshold registered before it is computed.

## 2. Scope

### 2.1 Fixed set-up (all arms)

- **Courses:** one set of 75 challenge validation courses. Layout ids are `layout_seed("val", 350000 + i)`
  for i = 0…74, so ids 1350000–1350074 (`config.py:8-11`). Flight command for every arm:
  `--split val --layout-offset 350000 --episodes 75 --seed 0` (layout = `layout_offset + seed + episode`).
  `scripts/prescan_layouts.py --split val --start 350000 --count 75 --search 0` must report all 75 generable
  and `span_start == 350000` (the script exits 0 even when the span moved, so the field is checked). If any fails, stop for the user; there is no silent substitution. Sparse courses are not
  flown in this phase.
- **Range registration** (before any flight): `data/planned-ranges.json` gets the row
  `{"name": "phase 05 fix-arm courses", "first": 1350050, "last": 1350074, "scenarios": ["challenge"]}`; the
  existing 1350000–1350049 row is re-labelled as repurposed by phase 05 (E1 is set aside, §2.3);
  `seed-ranges.md` is updated to match. Flight outputs and per-step logs live under `runs/phase05/<arm>/`,
  never under `data/`, so `check_ranges.py` does not see them as entering a planned range.
- **Arms:** A baseline `mpc`, B, C and D each fly all 75 courses. That is 300 episodes. The other 200 of the
  500 remaining validation episodes are held back and need the user's approval to spend.
- **World model:** every arm plans with the same weights, from
  `runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt`, single member, calibrated one-step head. The arms
  then differ only in the fix. *Disclosed narrowing:* this is not the shortlist's best one-step model. Its
  lead head cost 0.011–0.031 of 10-step skill (results.md gate 2). Using `mixed+mpc` for A–C and lead5 only
  for D would confound the D-vs-C comparison with a model change. Every `summary.json` records the sha256 of
  the checkpoint file it loaded.
- **Seeds:** `--seed 0` for every arm. Planner noise is not paired across arms (phase 04 spec §8, E15).
  Pairing is by course.
- **Per-step log** for every arm, which phase 04 did not have: episode, step, layout id, raw and final action,
  number of firing rays, whether the command changed, lead alarm probability (D), subgoal (B), minimum LiDAR
  range, and true clearance. Amendment 2 requires every arm to log rule firings per step: A, B, and D's
  ungated steps log the **shadow** veto (§3.2 computed on the planner's action, not applied). True clearance
  is privileged: it is computed **offline** from the logged positions and the course's boxes
  (`veto_gate_check.py:box_distances`), never inside the loop, and no controller reads it.
- **Baseline evidence is from other models.** The rule probe's 45/50 used `runs/world-matrix/mixed/seed0/world.pt`
  (results.md line 730). The 17% firing fraction and the 4–6 of 11 vetoed gate passes come from
  `val-mpc-challenge`, which an earlier planner flew. A with `mixed+mpc-lead5` may crash at a different rate,
  so the power figures and the C4 band in §4 are anchored on those models. Disclosed, not corrected.
- **Test courses** 2450000–2450099 stay unflown. Never run `eval-world --split test` or `lead_time.py --split test`
  in this phase.

### 2.2 Tasks in order (riskiest and most-depended-on first)

0. **Stopping distance at several speeds.** `scripts/braking.py:measure` on `EnvConfig(scenario="empty")`:
   forward and sideways at 0.2, 0.4, 0.6 and 0.8 m/s, and diagonal at the matching speeds ×√2. The three
   points measured so far are all near top speed (forward 0.1499 m and sideways 0.1489 m at 0.794 m/s,
   diagonal 0.1567 m at 1.0105 m/s; `runs/world-v2-matrix/braking.json`). The steady-speed window (spread
   < 0.01 over 5 steps) is untested at 0.2 m/s; the task checks it converges or stops for the user. Output: a
   stopping table `s(c)` over closing speed c. It is the **pointwise max over the three directions**, indexed by
   the `steady_speed` that `measure()` returns (not the commanded speed). It is piecewise linear between
   measured points, with `s(0) = 0`, and above each direction's top measured speed its last segment's slope
   continues (amendment A1, §8; originally held flat). No linear-vs-squared choice is
   made; the table is used as measured.
   *Disclosed:* vertical stopping (cap 0.4 m/s) is unmeasured, and the horizontal table is used for the
   vertical part of ±15°/±45° rays.
   **Blind-zone check (same task):** LiDAR rays start 0.09 m from the centre (`env.py` `_observation`).
   Contact is at 0.062 m, and the MPC gate-pass minimum was 0.070 m. A test places the drone 0.075 m from a
   wall in the env and asserts that the facing ray reads < 0.09 m. If it reads 5.0 m (no hit from inside the
   box), stop for the user before task 2. The fix (a 5.0 m ray next to firing rays counted as a hit) changes
   §3.2.
1. **Tests for `scripts/veto_gate_check.py`.** Its pure functions (`keep_out`, `ray_closing`, `box_distances`,
   `gate_crossings`, `ray_firing`, `gap_statistics`, `check_path`) get tests in `tests/test_veto_gate_check.py`
   in the `load(name)` / `spec_from_file_location` style of `tests/test_braking.py`. Each is proven against a
   known-good and a known-bad fixture. Its quoted numbers stay provisional until these pass.
2. **Shared veto primitive.** `dreamnav/veto.py` (new) holds the keep-out and the ray projection used live
   (§3.2). `veto_gate_check.py` is not refactored onto it; one test checks that both give the same keep-out on
   a grid of speeds in [0, 0.794] m/s, using the old constant `STOP_DISTANCE` table. Above that range
   `keep_out` extrapolates linearly while the table was held flat (now extended, amendment A1, §8).
3. **Infrastructure:** ranges registered (§2.1); per-step log with shadow veto (§2.1); `scripts/nav_compare.py`
   (named in phase 04 spec §4.3, never written): paired by `layout_id`, with Wilson intervals on success,
   collision and timeout, exact McNemar on discordant pairs, a paired 95% interval on success differences, and
   a list of courses where an arm loses a baseline success and where it prevents a baseline collision. It
   compares every pair of arms (A–B, A–C, A–D, B–C, B–D, C–D; amendment 5). It is separate from the existing
   `compare_nav_episodes.py`, the G2 identity check, which is not extended; that script ignores the new row
   fields.
   **Controller wiring:**
   - The new controller names are `mpc+subgoal` (B), `mpc+veto` (C) and `mpc+lead-veto` (D).
   - Each one gets an entry in the `env.controller_label` dict (`evaluate.py:133`, which raises `KeyError`
     otherwise).
   - Each joins the planner-building sets at `evaluate.py:42` and `:256`; `:97` raises "Unknown controller"
     otherwise.
   - Each gets CLI flags: `--stop-table` for C/D, and `--lead-checkpoint` / `--lead-threshold` for D.
   - `summary.json` gains `arm`, `privileged` (B only, otherwise `[]`) and `checkpoint_sha256`.
4. **Arm A and arm B flights.** B flies first among the fixes (user, 2026-11-28), so at least one fix is
   measured if time runs short.
5. **Arm C flight.**
6. **Lead alarm (D prerequisites, phase 04 plan T11 step 7 a–c):**
   - (a) Platt fit of the lead-5 logits on lead labels (`data.py:lead_labels(collisions, 5)`) over
     `VAL4 = data/val-sparse-v2 data/val-challenge-v2 data/val-mpc-sparse data/val-mpc-challenge`. It is
     written to a **new file** `runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal-lead.pt` (a copy of
     `world-cal.pt` plus `lead_a`, `lead_b`); `world-cal.pt`, which A–C flew, is never rewritten. A test
     asserts `collision_a`, `collision_b` and `risk_threshold` in the new file equal those in `world-cal.pt`.
     The fit is refused if `lead_a <= 0`. D loads `world-cal-lead.pt`; its weights are identical to A–C's.
     `calibrate.py` has no lead code, so the plan names the function; the fit uses teacher-forced lead logits.
     *Disclosed:* `sigmoid(a·z + b)` with `a > 0` is monotone, so under D0's base-rate matching the Platt fit
     does not change D's behaviour. It is for reporting calibrated probabilities only.
   - (b) A threshold `lead_risk_threshold` set on `data/val-mpc-sparse data/val-mpc-challenge` by rule D0 in
     §4. The rule is committed into `predictions.md` before the threshold is computed.
   - (c) Planner latency with the lead head read, single member, lead5 model, phase 04 T2 protocol
     (`--split train --layout-offset 900500`), p95 ≤ 100 ms.
7. **Arm D flight.**
8. **Results, one figure, README, gates, merge.**

### 2.3 Set-aside ledger (not in this phase)

| Item | Source | Why set aside |
|---|---|---|
| E1 runs A–D (config / uncalibrated / ensemble-disagreement selection) | phase 04 spec §4.3 | User 2026-11-28: replaced by fix arms |
| E1 step 2, 600 test-course episodes | phase 04 spec §4.3 | Kept for a final confirmation after arms are chosen; needs its own approval |
| Rule as a clearance cost on predicted LiDAR | amendment 2 / T11 step 7 | Deferred, amendment 4 |
| Disagreement-weight run, lead-10 heads, a 3-member lead ensemble | phase 04 | User picked single-model lead5 |
| Sparse closed-loop results | — | Route subgoals need `env.paths`, which is `None` outside challenge (`env.py`) |
| Combined arm B+C | — | User chose 4 arms; 200 held-back episodes could fly it later with approval |
| PPO on challenge courses | user's team message draft | Team work, not this phase; nobody has a branch on `origin` (checked 2026-11-28) |
| Veto margin sensitivity (0.165 m) | gate 2 point 1 | Margin fixed at the MPC near-surface p90 |
| Limit on how much each planner command may change per step | T3b speed follow-up (results.md) | Planner change; it would curb the stop-to-full-speed bursts behind the overspeed. Follow-up idea only |
| Vertical braking measurement | review rev 1 #13 | Horizontal table used, disclosed (task 0) |

## 3. Arm definitions

### 3.1 B — route subgoals

- New class `RouteSubgoalController` in a new module `dreamnav/route_subgoals.py`. The module docstring and
  `summary.json` (`"privileged": ["map A* path", "true position"]`) say it reads the map.
  `tests/test_no_privileged_access.py` keeps scanning `Controller` and `CEMPlanner` unchanged. The new class is
  outside that scan on purpose and does not subclass-edit `Controller`. A new guard test asserts the class
  name carries the label and the summary field is written. The attribute scan misses subscripts. A second
  guard (AST) therefore asserts that `info["position"]` and `env.paths` are read only inside
  `RouteSubgoalController` and the `set_context` call site.
- **Call path:** `act(obs)` gets no `info` today (`evaluate.py:157`). The episode loop in `evaluate.py` calls
  `controller.set_context(env, info)` before `act` only when the controller defines `set_context`
  (`hasattr`); `Controller` does not define it, so existing controllers are untouched.
- Each step: take the true position (`info["position"]`) and the stored leg path `env.paths[leg]` (2-D xy,
  `layouts.py:199`; vertices 0.02–0.07 m apart, and paths around blockers can fold back). The leg is
  `info["waypoints_reached"]`. Project the position onto the path, **monotone in
  arc length**: search forward only from the leg's previous projected arc length, which never decreases. Then
  take the point `L = 0.8 m` further along, clamped to the leg's end, which is the
  waypoint. The subgoal's z is the waypoint's z (goals vary 0.9–1.6 m, `layouts.py:127`). Hand the planner an
  observation whose goal slots `obs[41:44]` are replaced by that subgoal minus the position. *L is fixed here,
  not tuned on the 75 courses*: 0.8 m is about one planning horizon of reach (10 steps × 0.1 s × 0.8 m/s).
- **Same observation in both planner calls.** `update` passes its obs to `planner.observe_transition`
  (`evaluate.py:123`, `planner.py:49-52`). B substitutes the subgoal there too, with the subgoal that `act`
  used at that step, so the GRU history and the rollout root agree on `obs[41:44]`. A test asserts it.
  `goal_changed` stays env-derived (`env.py:215`, `reached and not success`) and unchanged: the planner reset
  already fires only on a waypoint change.
- *Disclosed effects:* the rollout's goal bonus and survival cutoff (`planner.py:83-85`, radius 0.3 m) now fire
  at the subgoal, not the waypoint. The GRU was trained with the true waypoint in `obs[41:44]`, and a nearer
  subgoal is in-range but distributed differently. Recorded, not corrected.

### 3.2 C — velocity veto

`dreamnav/veto.py:veto(action, obs, stop_table, margin=0.057)`, applied after `planner.act(obs)` inside the
controller:

1. Rays `d_i` and ranges `r_i` come exactly as `dreamnav/rule.py:predicted_clearance` computes them: ranges
   `obs[:32]` in metres (`env.py:157`), rays `lidar_directions() @ R.T` with `R` from the Euler angles
   `obs[35:38]`. A test holds both to the same rays.
2. The commanded world velocity is `u = heading_rotation(obs[37]) @ (a[:3] * [0.8, 0.8, 0.4])`
   (`config.py:31-32`); `v = obs[32:35]` is the measured world velocity.
3. Closing speed per ray `c_i = max(0, d_i · v, d_i · u)`: the larger of measured and commanded, so a drone
   hovering near a wall is still vetoed when it is commanded into it.
4. Keep-out `k_i = 0.062 + s(c_i) + 0.1·c_i + margin`. The terms are contact distance, the stopping table from
   task 0, a one-decision-step allowance and the sensor allowance. This is the formula of
   `veto_gate_check.py:keep_out` with the table in place of its single constant. `braking.py:measure` starts
   braking at the step where zero is commanded, which is the same decision point the veto has, so the
   `0.1·c_i` term is a conservative allowance, not a measured delay. It is kept, per amendment 2.
5. Firing rays F are those with `r_i < k_i` and `c_i > 0`.
6. Exact projection of `u` onto the cone `{w : d_i · w ≤ 0 for all i ∈ F}`. Solve
   `λ = scipy.optimize.nnls(D_Fᵀ, u)`, where the columns of `D_Fᵀ` are the firing `d_i`, and set
   `u' = u − D_Fᵀ λ`. This is the nearest allowed command. It has no ordering, no tie-break and no zero-out
   fallback. The rev 1 sequential pass gave `(−0.110, 0, ±0.110)` for a level drone 0.15 m from a wall, with
   all four azimuth-0 rays firing. Tests (known-good):
   - wall ahead, `u = (0.8, 0, 0)` → `u' = (0, 0, 0)`;
   - the same with a lateral 0.3 → `u' = (0, 0.3, 0)`.

   The known-bad fixture is the sequential pass, which must fail those tests.
7. Map back: `a[:3] = (heading_rotation(obs[37]).T @ u') / [0.8, 0.8, 0.4]`. If `max|a[:3]| > 1`, divide
   `a[:3]` by that max: a uniform rescale keeps the direction, so `d_i · u' ≤ 0` still holds. There is no
   per-axis clip. A test asserts `d_i · u ≤ 1e-9` after the map-back. `a[3]` (yaw rate) is unchanged.
   *Amendment 3 says "closing speed per ray". Step 3 extends it to commanded closing speed. This needs the
   user's nod at spec approval.*
8. The planner's warm start (`planner.mean`) is **not** cleared. C is a pure output filter, unlike the
   probe's hover, which cleared it.

The veto logs the number of firing rays per step and whether the command changed by more than 1e-6.

### 3.3 D — lead alarm gating the veto

- Every step, the planner reads the lead head (`GRUWorldModel.step(..., return_lead=True)`) along its chosen
  best sequence. It applies `sigmoid(lead_a·logit + lead_b)` and takes the **max over the 10 rollout steps**:
  the alarm `p_lead`. The winner's leads are stored the way `risks` is stored, with no extra rollout. On
  fallback steps (the planner returns zeros: risk above threshold, no valid candidate, non-finite obs) there is
  no best sequence. There `p_lead = NaN` is logged and no veto runs.
- The veto of §3.2 runs only on steps with `p_lead ≥ lead_risk_threshold`. Otherwise the planner's action
  passes unchanged (the shadow veto is logged).
- Today `_member_rollout` does not request `return_lead` (`planner.py:65`). D adds that path, which is off
  unless D is selected. G2/G3 check that the existing controllers (A) stay bit-identical against
  `~/dreamnav-golden/p04`. B, C and D have no golden; unit tests instead show: D with τ = +∞ produces A's
  actions; D with τ = 0 produces C's actions; and requesting `return_lead` does not change the step's other
  predictions.
- *Disclosed:* this alarm statistic (max over the planner's 10-step rollout) was never validated. Gate 2's
  V-L validated the max over 3 logged steps (`lead_time.py:41-67`).

## 4. Pre-registered predictions (`predictions.md` part 5, committed before any arm flies)

Parts 1–4 stay frozen. Each prediction states its fail condition. Results go on `Result:` lines only.
Significance means exact McNemar two-sided p < 0.05 on the 75 paired courses. With few discordant pairs a
null result is reported as "not shown", not as "no effect".

*Power, stated in advance.* A crashes on about 90% of challenge courses and succeeds on about 5%
(`lead-time.json` 169/180 crashes; probe 45/50). Exact McNemar needs discordant splits of at least 6–0,
8–1 or 10–2 (9–2 gives p ≈ 0.065). For success (B1) this gives roughly 70% power for a true gain of 15
points and about 20% for 7 points. For collisions (C1) the minimum detectable reduction is of the same
order, about 15 points. Wilson 95% half-width at p = 0.1, n = 75 is about ±0.07. Effects below about 10
points are expected to be "not shown".

- **S0 (stopping).** `s(c)` is non-decreasing in c, and `s(0.2) < 0.10 m`. Fails if either is false.
- **B1.** B has more successes than A, significant. Fails otherwise. Subgoals target the loiter-at-wall
  failure directly.
- **B2.** B has no more collisions than A. Fails if B's collisions exceed A's.
- **C1.** C has fewer collisions than A, significant. Fails otherwise.
- **C2.** C has more timeouts than A, significant. Fails otherwise. This is the stall prediction.
- **C3.** C does not gain successes over A. Fails if the paired 95% interval on C − A success lies entirely
  above 0 or its point estimate exceeds +0.05. Sideways motion earns no progress toward a goal behind a wall.
- **C4.** C's rays fire (any firing ray, §3.2 step 5) on 10%–30% of logged steps, pooled. Logged
  `val-mpc-challenge` gave 17% trigger-active at the 0.05 m placeholder; this is the same statistic. Fails
  outside that band. The changed-command fraction and the per-episode median firing fraction are reported
  beside it, with no band.
- **C5.** C loses at least one course that A succeeds on, and that course's per-step log shows the veto
  changing the command within 10 steps of the gate pass A made. Fails otherwise. MPC's few gate passes were
  vetoed 4–6 of 11 on logged flights.
- **D0 (threshold rule, fixed before computing).** Logged episodes end at the crash, so a window at step t
  rolls `min(10, T − t)` logged actions. Without that, no window could both have 10 future actions and be
  positive. `p_lead` at t is the max of the calibrated lead probabilities over those rollout steps, which is
  the same statistic as at flight time, truncated at the episode's end. The hidden state is warmed from the
  last goal change, as in `lead_time.py:model_scores` (lines 52–58). Windows whose rollout crosses a goal
  change are excluded. The label matches the alarm's reach: with a lead-5 head (label at s means a crash in
  s…s+4), rollout step k ≤ 10 reaches up to k + 4 steps ahead. The label is therefore "crash within t…t+14".
  The plan pins that index against `lead_labels` before the threshold is computed. Choose
  `lead_risk_threshold` so that the fraction of windows with `p_lead ≥ τ` equals the fraction with a positive
  label (base-rate matching; this is *not* `quantile_threshold`, which matches member firing fractions).
  Refused if fewer than 50 positive windows.
- **D1.** D's changed-command fraction is at most 0.5× C's. Fails otherwise.
- **D2.** D is not significantly worse on collisions than C (D-vs-C McNemar) and not significantly worse than
  A (D-vs-A McNemar). Fails if either test shows D with significantly more collisions.
- **D3.** D's planner p95 latency, measured by the task 6(c) protocol, is ≤ 100 ms. Fails otherwise. One
  member was 18–21 ms in phase 04 smoke 6; that was measured on `mixed+mpc`, not lead5.

## 5. Acceptance and gates

- Full suite green, with the count recorded. `dreamnav smoke`. G2 and G3 against `~/dreamnav-golden/p04`,
  bit-identical for the existing controllers: the veto, subgoal, shadow-log and lead paths are off by
  default. G5 `check_ranges.py data --retired data/flights`, with the new span registered. G6.
- Guard tests (privilege label, ray identity with `rule.py`, veto projection, B's matching observations, D's
  τ = ±∞ identities, calibration keys unchanged in `world-cal-lead.pt`) each proven against a known-good and
  a known-bad fixture.
- One figure: paired outcomes by arm against A (success, collision and timeout counts, with courses lost or
  gained). That makes 4 of the 4-figure budget across the project reports (phase 04 used 3).

## 6. Live-smoke checklist (real WSL runs, never mocked)

1. Task 0 table produced; the 0.2 m/s run reaches steady speed.
2. Before each 75-course flight: one episode of that arm on `--split train --layout-offset 900500`. Check that
   `summary.json` names the arm, the checkpoint and its sha256, that the per-step log has one row per step
   with the shadow or live firing count, and that B logs `privileged`.
3. C on that smoke episode: at least one vetoed step if it gets near a wall; and on a hand-built observation
   (test) the projection removes only the closing component.
4. D: lead calibration keys present in `world-cal-lead.pt`; `p_lead` logged each step; latency is measured
   in this run.
5. Each 75-course flight: 75 rows, all layout ids 1350000–1350074, `nav_compare.py` against A exits 0.
6. One README command, run verbatim.

## 7. Risks and open points

- **Stall at the keep-out boundary:** the cone projection can leave the drone holding still at the boundary,
  and those steps inflate C4's firing fraction. The per-episode median is reported for that reason.
- **LiDAR blind zone:** task 0's check. If rays starting inside a box return 5.0 m, the veto releases at the
  closest approach.
- **Vertical axis:** the 0.4 scale and floor or ceiling rays. The veto applies to all 32 rays, including
  vertical ones, with the horizontal stopping table (disclosed, task 0).
- **D0 statistic mismatch:** the alarm at flight time follows the planner's own sequence, not logged actions.
  The threshold is therefore matched on logged actions only.
- **Budget:** 300 of 500. Any reflight (bug found after a flight) spends the held-back 200 and is recorded.
  A flight is never re-run silently.

## 8. Amendments after approval

**A1 (2026-11-29, at the user's instruction, before arm C flies).** The stopping table is no longer held flat
above its top measured speed (1.116 m/s on the diagonal). Each direction's last segment's slope continues
above its own top point (never negative), and `s(c)` stays the max over the three directions. Reason: logged
plain-MPC flights exceed 1.116 m/s on 3.3% of pre-impact steps (results.md, T3b speed follow-up), and a flat
table makes the veto trigger latest when the drone is fastest. Test `e44747c`, code `03ad186`.

**A2 (2026-11-29, report-only).** For each crash in A and in C: the peak step-average speed over the last
five steps before impact and whether it exceeds 1.116 m/s; the two arms' shares of overspeed crashes are
reported side by side. No pass condition. Added to `predictions.md` part 5 before any arm flies.

**Known limits arm C carries (recorded, not tuned):**

- The stopping table was measured from steady flight. During a burst the drone is still tilted and
  accelerating, and the roughly 0.25 s it takes to level out adds distance the table does not count. A1
  helps at high speed but does not cover this.
- The veto may make bursts more common: a near-stop at a wall followed by a large planner command is the
  pattern seen in the T3b smoke. This is part of what arm C measures; A2 exists to show it.
