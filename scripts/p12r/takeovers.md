# Phase 12r delegation takeovers

## T1 rotation ports (2026-12-04)
- Run 20261204T140144-bc93: infrastructure, not counted. The router was down (`qwen.ps1 up` starts nothing; the router log was last written on Dec 3); 0 tool calls. The router was started by hand with the same arguments.
- Run 20261204T140622-cc37 (delegation 1): no diff. The agent hit `stopReason: length` while reasoning, before its first write.
- Run 20261204T140819-8045 (delegation 2, tightened block saying "transcribe, write first"): a wrong diff. Every formula was transcribed correctly, but three `torch.where` selections broadcast a `[N]` condition against `[N, k]` branches (RuntimeError): the two Bullet gimbal selects, and the scipy matrix→quat case select. The block's pseudocode for the latter dropped scipy's `keepdims=True` on the argmax, so part of the fault is the block's.
- Taken over by Claude: `(sarg <= -0.99999)[..., None]`, `(sarg >= 0.99999)[..., None]`, and `torch.argmax(decision, dim=-1, keepdim=True)`. Everything else is Qwen's code as returned.
- Plan test gap found by the mutant battery: mutant (d) (remove the scipy gimbal branch) survived, because every stratum is built with extrinsic "xyz", which never reaches scipy's intrinsic-XYZ gimbal. Added the `exact_gimbal_quats` stratum (intrinsic "XYZ", middle angle within 1e-8 of ±π/2) to the three parametrised tests, giving 15 tests instead of 12. Mutant (d) is now red.
