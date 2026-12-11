# Phase 12r delegation takeovers

## T1 rotation ports (2026-12-04)
- Run 20261204T140144-bc93: infrastructure, not counted. The router was down (`qwen.ps1 up` starts nothing; the router log was last written on Dec 3); 0 tool calls. The router was started by hand with the same arguments.
- Run 20261204T140622-cc37 (delegation 1): no diff. The agent hit `stopReason: length` while reasoning, before its first write.
- Run 20261204T140819-8045 (delegation 2, tightened block saying "transcribe, write first"): a wrong diff. Every formula was transcribed correctly, but three `torch.where` selections broadcast a `[N]` condition against `[N, k]` branches (RuntimeError): the two Bullet gimbal selects, and the scipy matrix→quat case select. The block's pseudocode for the latter dropped scipy's `keepdims=True` on the argmax, so part of the fault is the block's.
- Taken over by Claude: `(sarg <= -0.99999)[..., None]`, `(sarg >= 0.99999)[..., None]`, and `torch.argmax(decision, dim=-1, keepdim=True)`. Everything else is Qwen's code as returned.
- Plan test gap found by the mutant battery: mutant (d) (remove the scipy gimbal branch) survived, because every stratum is built with extrinsic "xyz", which never reaches scipy's intrinsic-XYZ gimbal. Added the `exact_gimbal_quats` stratum (intrinsic "XYZ", middle angle within 1e-8 of ±π/2) to the three parametrised tests, giving 15 tests instead of 12. Mutant (d) is now red.

## T2 constants and PyBullet oracle (2026-12-04)
- Run 20261204T141644-9608 (delegation 1): a faithful transcription of the block; 5/6 green. The failure is the plan's, not the delegate's: the plan names both an attribute `oracle.pid` (the DSLPIDControl whose coefficients the constants test reads) and a method `oracle.pid(...)`, so the instance attribute shadowed the method (TypeError).
- Fixed by Claude, not re-delegated (plan defect): the method body moved unchanged into `_OraclePID(DSLPIDControl).__call__`, and `self.pid = _OraclePID(...)`, so `oracle.pid` is both. Everything else is Qwen's code as returned.
- Mutants (a) KF·(1+1e-12), (b) PROP_POS[0]↔[1], (c) pid returns pre-call members: all red (scripts/p12r/t2_mutants.sh). Its first run left mutant (a) in the tree: the p08 header's `set -euo pipefail` killed the script at the first red pytest, before the restore. Caught, restored from the pre-mutation backup, the script now has `set +e` and an EXIT trap that restores.

## T3 rigid-body step (2026-12-04)
- Run 20261204T142513-975a (delegation 1): pass. 12/12 green first time, diff faithful to the block. Mutants (a) k2=0, (b) no gyro term, (c) yaw sign flip, (d) no rpm clip: all red (scripts/p12r/t3_mutants.sh). No takeover.

## T5 batched DSLPID port (2026-12-04)
- Run 20261204T142850-8163 (delegation 1): a wrong diff. A faithful line-by-line transcription, but it multiplied the tuple constants directly (`C.P_COEFF_FOR * pos_e` → TypeError, tuple repetition) although the block said to convert tuples with `torch.tensor`; 5/6 red.
- Run 20261204T143019-a4ed (delegation 2, block tightened with the literal tensor-conversion lines): pass. 6/6 green, diff faithful. Mutants (a) wrap rpy diff to [−π, π], (b) repack [x,y,z,w], (c) drop the [0:2] integral clip, (d) torque clip ±3000, (e) extrinsic 'xyz' euler: all red (scripts/p12r/t5_mutants.sh). `cur_ang_vel` confirmed unused in the installed DSLPIDControl.py. No takeover. Full suite 787 passed.

## T6 env sim-state extract/restore (2026-12-04)
- Run 2026-12-04 (delegation 1): pass, verbatim transcription of the block (env.py +39 lines, insert only). No takeover.
- PLAN DEFECT (user decision A, 2026-12-04): the plan's 1e-9 restored-vs-uninterrupted test cannot pass. PyBullet `resetBasePositionAndOrientation` zeroes the angular velocity (handled: pose then velocity), and `resetBaseVelocity` with the SAME values keeps the base velocity exactly but shifts the cached velocities of the 5 fixed-joint links by ~5e-3, so step 1 diverges by up to 1.7e-2 rad/s. `saveState/restoreState` diverges identically. A fresh env replaying actions from reset is exact (0.0).
- FINDING, drift of restored vs uninterrupted (scripts/p12r/t6_drift.py, layout 700501, uniform(-1,1) actions; 32 nav steps): pos 3e-5..5e-5 m at step 1, ≤4.9e-4 m by step 4, 4e-3..1.4e-2 m by step 8, 3e-2..9e-2 m max; ang vel 4e-3..2e-2 at step 1, up to 3 rad/s. A fast state (|v| 0.93, crashes after 4 steps) matches the early curve. The closed loop amplifies a 5e-3 perturbation to ~0.1 m within 16 steps, so restored states are only comparable to PyBullet for a few steps.
- RULE (user): any GPU-sim vs PyBullet test on states from real flights replays from reset; restored states only where a synthetic state is unavoidable (T11 wall test), judged against this drift bound, not zero.
- Tests rewritten: two restores replay bit-identically; restored vs uninterrupted within 10x the measured 4-step drift (pos 4.9e-3, vel 7.4e-2, ang vel 1.9); get-after-set returns the saved dict (atol 1e-12); dropping last_rpy diverges; layout mismatch raises. Test actions scaled x0.3: with uniform(-1,1) the attitude loop saturates (P_TOR 70000 vs the ±3200 torque clip) and masks last_rpy and the integrals (the dropped-last_rpy test gave exactly 0.0).
- Mutants (a) skip `_updateAndStoreKinematicInformation`, (b) do not restore integral_rpy_e (caught only by get-after-set: I_TOR=(0,0,500) is too weak to show in the trajectory), (c) do not restore yaw_target: all red (scripts/p12r/t6_mutants.sh).

## T7 gpusim lidar + clearance (2026-12-04)
- Run 20261204T175517-0c45 (delegation 1): pass, verbatim transcription of the block (0 diff lines vs block code). No takeover of the delegated diff.
- Claude test edits after delegation: penetration-coverage guard 30 -> >=20 (seed 11 gives 29); SLSQP reference made multi-start (10 best samples; one start stalled on a face pose, ref 20.40 mm vs true <=17.07 mm); new test_clearance_plane_tilted_drone (reference = min z over sampled cap rims) because mutant c (plane = z - radius) survived the block's tests. t7.sha re-recorded.
- Plane = plane.urdf collision box, centre (0,0,-5) half (100,100,5); drone-plane collision is NOT disabled in BaseAviary.
- FINDING: alternating projections are exact but slow on near-tangent poses: 64 iters max err 2.6e-4 (14/300 bad), 256 -> 1.1e-4, 1024 -> 4e-13. Claude edit in geometry.py: CLEARANCE_ITERS=1024 with a CLEARANCE_CHECK=32 early exit.
- GPU timing (4090, N=4096, B=16, per clearance call, x6 per env step): fp32 64 it 10.8 ms; 1024 it 165 ms, 73.9 ms with early exit (~9k env-steps/s ceiling); fp64 1024+exit 134.5 ms; lidar 1.1 ms fp32 / 3.4 ms fp64.
- USER DECISION (A, 2026-12-04): keep exact 1024 + early exit; if T15 throughput or the A1 10x pre-check fails, switch to certified-bounds contact (iterate per row only until the contact verdict is certain).
- Mutants a, b, c, c2, d, e all red (scripts/p12r/t7_mutants.sh). Full suite 891 passed; ruff clean on T7 files (repo-wide count is pre-existing files only).

## T8 lidar convention + contact δ (2026-12-04)
- Claude task by plan (no delegation). Deviation from plan: per-feature δ (plan's fallback) replaced by a box-shrink model (`CONTACT_SHRINK` 1.2 mm + single `DELTA` 3.9 mm), because Bullet's edge/corner rounding makes the offset a box property, not a δ per feature; tested by test_contact_shrink_moves_face_gap_by_shrink.
- E4 threshold 99.5 % -> 99.0 % (user decision, measured noise floor); see part1-results.md §T8.

## T9 subgoal + gp copy (2026-12-04)
- Not delegated: 9b43f25 is already an ancestor, so the task collapsed to one verbatim 64-line extract (git show | sed, diff-verified) and Claude's own tests; a delegate retyping it would only add risk. Recorded here as a takeover by scope, not after a failed delegation.

## T11 GpuSim batched env step (2026-12-04)
- Delegated; runs 1–2 were infra failures (0 turns): the block file was saved as cp1252 (one em dash), bestofn.py crashed on utf-8 decode before any agent ran. Converted to UTF-8; run 3 produced a verbatim file. Not counted as re-delegations.
- Claude edit outside the block: `dreamnav/gpusim/dynamics.py` force_quat (1e732fd), from the PyBullet force-frame finding (part1-results §T11).

## T13 gate harness (2026-12-04)
- Delegated twice (runs 20261204T220226-3ee0, 20261204T220307-5203); both ended with 0 turns in 2–3 s and no stderr. Not the T11 encoding fault: the block is valid UTF-8, no BOM, LF. The likely cause is plan size (47 KB, the delegate warns above 16 KB), but it was not diagnosed. Taken over after the second failure: Claude copied the block's literal code (`gate.py` lines 64–895, `gate.sh` 900–906, diff-verified against the block). Green 31/31; mutants a–l, all 13 red; ruff clean.
- Claude edit to the subagent-written package before delegation: E2 passes on the **strict** bound, not the fallback, because T4 froze a strict-bound variant (part1-results §E2-fit) and the plan's T4 rule requires it; added `test_e2_passes_only_on_the_strict_bound`.

## A13/A14 clearance speed-up (2026-12-05)
- Not delegated, by scope: option A was diagnosed and dropped, then option B was designed under a 20:00 EST time box, and the fp32 penetration bug was found and fixed. Both needed judgement: the per-pair stop rule, the compile boundary, the fix rule, and the post-hoc equivalence rule. Claude wrote `geometry.py`, the penetration fixture test, and the `clearance_golden.py` / `step_profile.py` / `a1_precheck.py --compile` changes. Recorded as a takeover by scope, not after a failed delegation.
