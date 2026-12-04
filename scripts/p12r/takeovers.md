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
