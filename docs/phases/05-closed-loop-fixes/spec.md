# Phase 05 — closed-loop collision fixes: spec (rev 1, 2026-11-28)

Branch `yikai-closed-loop-fixes` off local `main` `55e7a21` (phase 04 stage W merged). Pushed to the fork
remote `yikai` only. This phase is the closed-loop half that phase 04's spec called stage E. Its decisions are
phase 04 gate 2 as decided by the user on 2026-11-28 (approval amendments 1–5, `Project/.claude/stage-w-approval.md`;
evidence in `docs/phases/04-data-and-world-model/results.md` "Review gate 2").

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
  for i = 0…74, so ids 1350000–1350074. Ids 1350000–1350049 are the registered E1 selection span
  (`data/planned-ranges.json`, `seed-ranges.md`). Ids 1350050–1350074 are unclaimed in `seed-ranges.md` and are
  registered by this phase before any flight. `scripts/prescan_layouts.py` must report all 75 generable. If any
  fails, stop for the user; there is no silent substitution. Sparse courses are not flown in this phase.
- **Arms:** A baseline `mpc`, B, C and D each fly all 75 courses. That is 300 episodes. The other 200 of the
  500 remaining validation episodes are held back and need the user's approval to spend.
- **World model:** every arm plans with the same checkpoint,
  `runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt`, single member, calibrated one-step head. The arms
  then differ only in the fix. *Disclosed narrowing:* this is not the shortlist's best one-step model. Its
  lead head cost 0.011–0.031 of 10-step skill (results.md gate 2). Using `mixed+mpc` for A–C and lead5 only
  for D would confound the D-vs-C comparison with a model change.
- **Seeds:** `--seed 0` for every arm. Planner noise is not paired across arms (phase 04 spec §8, E15).
  Pairing is by course.
- **Per-step log** for every arm, which phase 04 did not have: episode, step, layout id, raw and final action,
  number of vetoed rays, lead alarm probability (D), subgoal (B), minimum LiDAR range, and true clearance. True
  clearance is privileged and is logged for analysis only; no controller reads it.
- **Test courses** 2450000–2450099 stay unflown. Never run `eval-world --split test` or `lead_time.py --split test`
  in this phase.

### 2.2 Tasks in order (riskiest and most-depended-on first)

0. **Stopping distance at several speeds.** `scripts/braking.py:measure` on `EnvConfig(scenario="empty")`:
   forward and sideways at 0.2, 0.4, 0.6 and 0.8 m/s, and diagonal at the matching speeds ×√2. The three
   points measured so far are all near top speed (forward 0.1499 m and sideways 0.1489 m at 0.794 m/s,
   diagonal 0.1567 m at 1.0105 m/s; `runs/world-v2-matrix/braking.json`). The steady-speed window (spread
   < 0.01 over 5 steps) is untested at 0.2 m/s; the task checks it converges or stops for the user. Output: a
   stopping table `s(c)` over closing speed c, piecewise linear between measured points, `s(0) = 0`, held flat
   above the top measured speed. No linear-vs-squared choice is made; the table is used as measured.
1. **Tests for `scripts/veto_gate_check.py`.** Its pure functions (`keep_out`, `ray_closing`, `box_distances`,
   `gate_crossings`, `ray_firing`, `gap_statistics`, `check_path`) get tests in `tests/test_veto_gate_check.py`
   in the `load(name)` / `spec_from_file_location` style of `tests/test_braking.py`. Each is proven against a
   known-good and a known-bad fixture. Its quoted numbers stay provisional until these pass.
2. **Shared veto primitive.** `dreamnav/veto.py` (new) holds the keep-out and the ray projection used live
   (§3.2). `veto_gate_check.py` is not refactored onto it; one test checks that both give the same keep-out on
   a grid of speeds, using the old constant `STOP_DISTANCE` table.
3. **Infrastructure:** ranges registered (§2.1); per-step log (§2.1); `scripts/nav_compare.py` (named in phase 04
   spec §4.3, never written): paired by `layout_id`, with Wilson intervals on success, collision and timeout,
   exact McNemar on discordant pairs, and a list of courses where an arm loses a baseline success and where it
   prevents a baseline collision.
4. **Arm A and arm B flights.** B flies first among the fixes (user, 2026-11-28), so at least one fix is
   measured if time runs short.
5. **Arm C flight.**
6. **Lead alarm (D prerequisites, phase 04 plan T11 step 7 a–c):**
   - (a) Platt fit of the lead-5 logits on lead labels (`data.py:lead_labels(collisions, 5)`) over
     `VAL4 = data/val-sparse-v2 data/val-challenge-v2 data/val-mpc-sparse data/val-mpc-challenge`, stored as
     `lead_a`, `lead_b` beside `collision_a/b`. The fit is refused if `lead_a <= 0`.
   - (b) A threshold `lead_risk_threshold` set on `data/val-mpc-sparse data/val-mpc-challenge` by the rule in
     §4. The rule is committed into `predictions.md` before the threshold is computed.
   - (c) Planner latency with the lead head read, single member, phase 04 T2 protocol (`--split train
     --layout-offset 900500`), p95 under 100 ms.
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

## 3. Arm definitions

### 3.1 B — route subgoals

- New class `RouteSubgoalController` in a new module `dreamnav/route_subgoals.py`. The module docstring and
  `summary.json` (`"privileged": ["map A* path", "true position"]`) say it reads the map.
  `tests/test_no_privileged_access.py` keeps scanning `Controller` and `CEMPlanner` unchanged. The new class is
  outside that scan on purpose. A new guard test asserts the class name carries the label and the summary
  field is written.
- Each step: take the true position (`info["position"]`) and the stored leg path `env.paths[leg]`. The leg is
  the current waypoint index. Project the position onto the path and take the point `L = 0.8 m` further
  along it, clamped to the leg's end, which is the waypoint. Then hand the planner an observation whose goal
  slots `obs[41:44]` are replaced by that subgoal minus the position. *L is fixed here, not tuned on the 75
  courses*: 0.8 m is about one planning horizon of reach (10 steps × 0.1 s × 0.8 m/s).
- The planner's goal-change reset (`CEMPlanner` resets its hidden state and mean on `goal_changed`) must fire
  on a **waypoint index change only**, never because the subgoal moves each step. How the planner detects
  `goal_changed` today is verified in the plan. If it compares goal displacement, B passes the true goal
  change explicitly. This is the arm's main breakage risk.
- *Known shift:* the GRU was trained with the true waypoint in `obs[41:44]`, and a nearer subgoal is in-range
  but distributed differently. Recorded, not corrected.

### 3.2 C — velocity veto

`dreamnav/veto.py:veto(action, obs, stop_table, margin=0.057)`, applied after `planner.act(obs)` inside the
controller:

1. Rays `d_i` and ranges `r_i` come exactly as `dreamnav/rule.py:predicted_clearance` computes them: ranges
   `obs[:32]`, rays `lidar_directions() @ R.T` with `R` from the Euler angles `obs[35:38]`, same units. A test
   holds both to the same rays.
2. Closing speed `c_i = max(0, d_i · v)`, with `v = obs[32:35]` the measured world velocity.
3. Keep-out `k_i = 0.062 + s(c_i) + 0.1·c_i + margin`. The terms are contact distance, the stopping table from
   task 0, one decision step of delay and the sensor allowance. This is the formula of
   `veto_gate_check.py:keep_out` with the table in place of its single constant.
4. Firing rays are those with `r_i < k_i` and `c_i > 0`.
5. The commanded world velocity is `u = heading_rotation(obs[37]) @ (a[:3] * [0.8, 0.8, 0.4])`. For each
   firing ray, in ascending `r_i`, set `u ← u − max(0, d_i · u) d_i`. After the pass, if any firing ray still
   has `d_i · u > 0`, set `u = 0`.
6. Map back: `a[:3] = (heading_rotation(obs[37]).T @ u) / [0.8, 0.8, 0.4]`, clipped to [−1, 1]. `a[3]` (yaw
   rate) is unchanged.
7. The planner's warm start (`planner.mean`) is **not** cleared. C is a pure output filter, unlike the
   probe's hover, which cleared it.

The veto logs the number of firing rays per step. A step counts as vetoed if any ray fires and the command
changes by more than 1e-6.

### 3.3 D — lead alarm gating the veto

- Every step, the planner reads the lead head (`GRUWorldModel.step(..., return_lead=True)`) along its chosen
  best sequence. It applies `sigmoid(lead_a·logit + lead_b)` and takes the **max over the 10 rollout steps**:
  the alarm `p_lead`.
- The veto of §3.2 runs only on steps with `p_lead ≥ lead_risk_threshold`. Otherwise the planner's action
  passes unchanged.
- Today `_member_rollout` does not request `return_lead` (research report). D adds that path, which is off
  unless D is selected. A, B and C must stay bit-identical; G2 checks this.

## 4. Pre-registered predictions (`predictions.md` part 5, committed before any arm flies)

Parts 1–4 stay frozen. Each prediction states its fail condition. Results go on `Result:` lines only.
Significance means exact McNemar two-sided p < 0.05 on the 75 paired courses. With few discordant pairs a
null result is reported as "not shown", not as "no effect".

- **S0 (stopping).** `s(c)` is non-decreasing in c, and `s(0.2) < 0.10 m`. Fails if either is false.
- **B1.** B has more successes than A, significant. Fails otherwise. Subgoals target the loiter-at-wall
  failure directly.
- **B2.** B has no more collisions than A. Fails if B's collisions exceed A's.
- **C1.** C has fewer collisions than A, significant. Fails otherwise.
- **C2.** C has more timeouts than A. Fails if C's timeouts ≤ A's. This is the stall prediction.
- **C3.** C does not have more successes than A by a significant margin. Fails if C − A successes is
  significant in C's favour. Sideways motion earns no progress toward a goal behind a wall.
- **C4.** C is vetoed on 10%–30% of logged steps, pooled. Logged `val-mpc-challenge` gave 17% at the 0.05 m
  placeholder. Fails outside that band.
- **C5.** C loses at least one course that A succeeds on. Fails if none is lost. MPC's few gate passes were
  vetoed 4–6 of 11 on logged flights.
- **D0 (threshold rule, fixed before computing).** Compute `p_lead` on logged `val-mpc` windows by rolling the
  model over each window's next 10 logged actions, the same statistic as at flight time. Choose
  `lead_risk_threshold` so that the fraction of windows with `p_lead ≥ τ` equals the fraction whose lead-5
  label is positive (base-rate matching, the same idea as the ensemble `quantile_threshold`). Refused if
  fewer than 50 positive windows.
- **D1.** D is vetoed on fewer steps than C. Fails otherwise.
- **D2.** D's collisions lie between C's and A's, inclusive. Fails if D has fewer than C or more than A.
- **D3.** D's planner p95 latency is under 100 ms. Fails otherwise. One member was 18–21 ms in phase 04
  smoke 6.

## 5. Acceptance and gates

- Full suite green, with the count recorded. `dreamnav smoke`. G2 and G3 against `~/dreamnav-golden/p04`,
  bit-identical for the existing controllers: the veto, subgoal and lead paths are off by default. G5
  `check_ranges.py data --retired data/flights`, with the new span registered. G6.
- Guard tests (privilege label, ray identity with `rule.py`, veto projection) each proven against a
  known-good and a known-bad fixture.
- One figure: paired outcomes by arm against A (success, collision and timeout counts, with courses lost or
  gained). That makes 4 of the 4-figure budget across the project reports (phase 04 used 3).

## 6. Live-smoke checklist (real WSL runs, never mocked)

1. Task 0 table produced; the 0.2 m/s run reaches steady speed.
2. Before each 75-course flight: one episode of that arm on `--split train --layout-offset 900500`. Check that
   `summary.json` names the arm and the checkpoint, that the per-step log has one row per step, and that B
   logs `privileged`.
3. C on that smoke episode: at least one vetoed step if it gets near a wall; and on a hand-built observation
   (test) the projection removes only the closing component.
4. D: lead calibration keys present; `p_lead` logged each step; latency is measured in this run.
5. Each 75-course flight: 75 rows, all layout ids 1350000–1350074, `nav_compare.py` against A exits 0.
6. One README command, run verbatim.

## 7. Risks and open points for the review

- **`goal_changed`** detection under B (§3.1) can silently reset the planner every step.
- **Ray units:** if `obs[:32]` are normalised ranges, keep-out (metres) must be compared in the same units.
  The plan checks this against `rule.py`.
- **Non-orthogonal rays:** the sequential projection can re-add a component along an earlier ray. Step 5's
  final check zeroes the translation in that case. How often that happens is logged.
- **Vertical axis:** the 0.4 scale and floor or ceiling rays. The veto applies to all 32 rays, including
  vertical ones.
- **D0 statistic mismatch:** the alarm at flight time follows the planner's own sequence, not logged actions.
  The threshold is therefore matched on logged actions only.
- **Budget:** 300 of 500. Any reflight (bug found after a flight) spends the held-back 200 and is recorded.
  A flight is never re-run silently.
