# D1 notes for results.md (user review, 2026-12-04)

These are required content for the D1 part of `results.md` (T11). Source: `d1.json`, key `readings.maha_median`.

## 1. Lead with the P-wm control

P-wm's imagined hidden states drift to about the same distance as B-wm's (maha_median 10.7–13.3 from t003 on;
finals 11.6 / 12.9 / 11.3), and P-wm's goal progress does not collapse (finals 0.52 / 0.69 / 0.71). At the same
distance, B-wm has already collapsed: B-wm s0 is 0.40 at 11.2 and 0.27 at 12.3; B-wm s2 is 0.15 at 12.9.
So hidden-state drift on its own is not enough to cause the collapse, whatever the correlations show.
Stated fully: B-wm keeps going past P-wm's range (finals 14.7 / 14.5 / 16.2, P-wm max 13.3), so the
control rules out "drift to ~11–13 is sufficient", not "drift beyond ~14 is harmless".

## 2. Limitation of the registered correlation test (verdict stays "weakened")

Drift rises steadily through training, while B-wm's goal progress rises and then falls. A Spearman correlation
over the whole curve mixes both phases: the rising half pulls rho positive and the falling half pulls it negative,
so it can land near zero (observed +0.06 / +0.23 / −0.18) even if drift did cause the decline. The registered rule
stands and the verdict stays **weakened**.

**Exploratory only (not registered; cannot override the registered result).** The same Spearman, restricted to
checkpoints from each seed's goal-progress peak onward (chronological order t001…t020, final; script
`../_scripts/p13/d1_postpeak.py`):

| run | peak ckpt | n (from peak) | rho | n (strictly after) | rho |
|---|---|---|---|---|---|
| B-wm s0 | t003 | 7 | −1.00 | 6 | −1.00 |
| B-wm s1 | t010 | 4 | −1.00 | 3 | −1.00 |
| B-wm s2 | t003 | 7 | −0.75 | 6 | −0.60 |
| P-wm s0 | t010 | 4 | +0.40 | 3 | −0.50 |
| P-wm s1 | t007 | 5 | −0.50 | 4 | 0.00 |
| P-wm s2 | t010 | 4 | −0.60 | 3 | −0.50 |

After the peak, B-wm's decline goes with rising drift in all three seeds. The n are 3–7 checkpoints, and
monotone-in-time series give rho ≈ −1 for any two quantities that move in opposite directions over time, so this
shows co-movement, not cause; with item 1, it does not reopen the mechanism.

## 3. Reference-set caveat

The reference set uses only the first 100 steps of each real window (`real_hidden`, horizon=100). That makes it
lean toward early-in-window states. If imagined rollouts reach later states, part of the measured "drift" can be
later-in-flight states, which inflates B-wm and P-wm distances alike. The imagined starts are drawn from the same
held-out span and roll 16 steps (`imagined_hidden`, steps=16), which bounds but does not remove this. The
B-wm vs P-wm comparison is unaffected: both are measured against the same reference.
