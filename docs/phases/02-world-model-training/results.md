# Phase 02 — World-model training (results)

## Extension decision (spec §5)

Decided on 2026-11-26 from validation losses only, before any `eval-world` on a new checkpoint.

Best validation epoch of the five seed-0 runs:

| config | 30-epoch runs: best epoch (val loss) | 60-epoch runs: best epoch (val loss) |
|---|---|---|
| base | 29 (0.2123) | 58 (0.2027) |
| challenge | 28 (0.2996) | 31 (0.2987) |
| base-half | 30 (0.2352) | 53 (0.2324) |
| challenge-half | 28 (0.3239) | 51 (0.3152) |
| mixed | 26 (0.2579) | 59 (0.2515) |

`base-half/seed0` had its best epoch at 30, so the rule fired: all fifteen runs were repeated at 60
epochs. The 30-epoch `training.json` and `loss.png` files are kept under
`runs/world-matrix/_epochs30/`; their checkpoints were deleted, so nothing there can be evaluated.
Every evaluation in this document uses the 60-epoch checkpoints in `runs/world-matrix/<config>/seed<k>/`.

No seed-0 run has its best epoch at 60. Among the other seeds, `mixed/seed2` does (val loss 0.2564);
the rule allows one extension only, so this is recorded and not extended further. The base, base-half
and mixed runs were still improving late in training (best epochs 48–60), the challenge runs
plateaued early (best epochs 31–40).

Determinism: `base/seed0` rerun alone to `/tmp/p02/base-seed0` is identical to the matrix run
(`scripts/compare_training.py` exit 0) at both 30 and 60 epochs, so running five trainings in parallel
did not change the result.
