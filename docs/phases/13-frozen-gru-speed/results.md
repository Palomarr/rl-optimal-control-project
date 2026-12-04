# Phase 13 results: frozen-GRU training speed (salvage of phase 12), 2026-12-04

Spec rev 2 (ce48961), plan rev 2 (835a911). Pre-registration: Part 22 + `selection.json` at 3b839f0 (before any
fresh flight). Fresh span 1420000–1420149 (150 courses, now spent). All numbers below are read from the files
named beside them in this folder: `score12.json` (pinned `score12.py`, phase 12's P0–P7), `score13.json`
(`scripts/phase13_score.py`, P8–P10), `overhead.json`, `curves13.json`, `d1.json`.

## Headline
- **Learning in the frozen GRU is not faster than learning in the simulator once the GRU's cost is counted.**
  P-sim crosses the target T = 0.768 in 7–10 min (median 10). No P-wm seed ever crosses it in the 27.75-min budget.
  B-wm crosses in 3 min on 2 of 3 seeds, but only by **marginal** accounting. Counting the GRU's training plus the
  wall-clock of collecting its data (107 min), it crosses at about 110 min.
- **B-wm is good only at a narrow early checkpoint.** Its finals succeed on 0 of 150 fresh courses. At the
  checkpoint chosen on C (Amendment A), it succeeds on 0.67 of them (gp 0.82), and that held on fresh courses (P8).
  The fixed-model MPC planner on the same GRU (gru-B) still beats it: S 0.85 against 0.67 (P9). It also collides
  3× as often as P-sim (P10).
- **D1 does not support hidden-state drift as the cause of B-wm's collapse.** P-wm's imagined hidden states drift
  as far (maha 10.7–13.3) without collapsing.

## Predictions

| | Prediction | Number | Verdict | Source |
|---|---|---|---|---|
| P0 | P-sim challenge+subgoal ≥ 5/25 on C at 400k | gp 0.553 | holds | `score12.json` P0 |
| P1 | dream throughput ≥ 200× PyBullet | 175,997 / 1,969 = 89.4× | **falsified** | `score12.json` P1; `runs/phase12/throughput-*.json` |
| P2 | P-wm crosses in ≤ 1/3 of P-sim's time | ratio 2.775 (all 3 P-wm censored at 27.75 min, P-sim median 10 min) | **falsified** | `score12.json` P2 (ex-setup 2.801) |
| P3 | P-wm fresh success ≥ P-sim − 15 | 51.7 vs 140 of 150 | **falsified** | `score12.json` P3 |
| P4 | P-wm fresh collisions ≥ P-sim's | 78.3 vs 6.7 | holds | `score12.json` P4 |
| P5 | PPO updates ≥ 50% of P-wm wall-clock | median 0.820 (0.813–0.829) | holds | `score12.json` P5 |
| P6 | implausible exits ≤ 5% of P-wm episodes | median 0.091 | **falsified** | `score12.json` P6 |
| P7 | B-wm crosses with ≥ 10× fewer imagined transitions than P-wm | **not testable (no P-wm seed reached the target)**; literal `p7`: `{"bwm": 10510336.0, "pwm": null, "holds": false}` | not testable | `score12.json` P7 |
| P8 | B-wm `sel` fresh gp − C gp, median ≥ −0.10 | −0.017 (+0.009 / −0.036 / −0.017) | holds | `score13.json` P8 |
| P9 | gru-B fresh success > B-wm `sel` (paired) | +0.178 (SE 0.038; 74 W / 19 L / 57 T) | holds | `score13.json` P9 |
| P10 | B-wm `sel` collision rate ≥ P-sim `sel` | 0.109 vs 0.033 | holds | `score13.json` P10 |

P8 for the other arms (reported, not judged): P-sim −0.013, P-wm −0.061 (`score13.json` P8_reported). P-wm
`sel` lost 0.05–0.11 gp from C to fresh, so its selection was partly noise.

**D0** (dream sanity, `runs/phase12/d0.json`): over 2,000 logged challenge windows the dream crashes 0.00112 per
step against 0.00701 logged (6.3× under), and 24.6% of windows end implausible. The dream is too forgiving about
collisions, consistent with P4 and P10.

## Both accountings (`overhead.json`, fig 1, fig 2)
Overhead charged to the wm arms: GRU training 1529.0 s + train-data collection 4026.5 s + val-data collection
874.6 s = **6430.0 s (107.2 min)**, and 460,564 simulator transitions (400,242 train + 60,322 val). Calibration time
is not recorded anywhere, so it is not counted. The data time is uncapped: the GRU used 150k of each 200k
flights-local/challenge set.

| Run | crossing ckpt | marginal min | total min | sim transitions (total) |
|---|---|---|---|---|
| psim-s0 / s1 / s2 | t007 / t010 / t010 | 7 / 10 / 10 | 7 / 10 / 10 | 525,040 / 770,064 / 791,936 |
| pwm-s0–s2 | censored | > 27.75 | > 134.9 | — |
| bwm-s0 | censored | > 27.75 | > 134.9 | — |
| bwm-s1 / s2 | t003 / t003 | 3 / 3 | 110.2 / 110.2 | 460,564 / 460,564 |

Time to near-best (first point within one course SE of the run's max; `score13.json` near_best), marginal / total
min: P-sim 15 / 20 / 15 (same); P-wm 5 / 7 / 5 → 112.2 / 114.2 / 112.2; B-wm 3 / 7 / 3 → 110.2 / 114.2 / 110.2.

On **sample count**, the wm arms do use fewer simulator transitions than P-sim: 460,564 against P-sim's 525k–792k
at crossing. That saving is 1.1–1.7×, and P-wm's level never reaches T.

## Fresh flights (150 courses; `score13.json` table/arms; fig 3)

| | S | C | T | gp |
|---|---|---|---|---|
| P-sim final (s0/s1/s2) | 0.94 / 0.90 / 0.96 | 0.05 / 0.06 / 0.02 | 0.01 / 0.04 / 0.02 | 0.970 / 0.964 / 0.987 |
| P-wm final | 0.21 / 0.31 / 0.52 | 0.69 / 0.57 / 0.30 | 0.10 / 0.12 / 0.18 | 0.506 / 0.605 / 0.727 |
| B-wm final | 0 / 0 / 0 | 0.61 / 0.21 / 0.19 | 0.39 / 0.79 / 0.81 | 0.133 / 0.121 / 0.127 |
| P-sim sel (t015 / final / final) | 0.96 / 0.90 / 0.96 | 0.02 / 0.06 / 0.02 | 0.02 / 0.04 / 0.02 | 0.976 / 0.964 / 0.987 |
| P-wm sel (t010 / t007 / t010) | 0.23 / 0.39 / 0.52 | 0.75 / 0.51 / 0.36 | 0.01 / 0.09 / 0.12 | 0.503 / 0.677 / 0.704 |
| B-wm sel (t003 / t010 / t003) | 0.65 / 0.69 / 0.67 | 0.11 / 0.09 / 0.13 | 0.23 / 0.23 / 0.21 | 0.815 / 0.842 / 0.816 |
| gru-A (`mpc`) | 0.09 | 0.91 | 0.00 | 0.377 |
| gru-B (`mpc+subgoal`) | 0.85 | 0.15 | 0.01 | 0.942 |

Seed spread of arm means (min–max over seeds), gp: P-sim 0.964–0.987; P-wm final 0.506–0.727, sel 0.503–0.704;
B-wm final 0.121–0.133, sel 0.815–0.842. B-wm `sel` is the tightest arm across seeds. P-wm's seeds differ by 0.2 gp.

Paired per-course arm means (`score13.json` paired), S difference, mean (SE):
- **Finals:** P-sim − gru-B +0.087 (0.032); P-wm − gru-B −0.502 (0.036); B-wm − gru-B −0.847 (0.030);
  P-wm − P-sim −0.589 (0.025); B-wm − P-sim −0.933 (0.013).
- **`sel`:** P-sim − gru-B +0.093 (0.031); P-wm − gru-B −0.464 (0.037); B-wm − gru-B −0.178 (0.038);
  P-wm − P-sim −0.558 (0.027); B-wm − P-sim −0.271 (0.026).

**Env return** (Part 21 secondary curve; mean `return` on C, `curves13.json`):

| Run | return at sel | return at final |
|---|---|---|
| psim-s0 / s1 / s2 | 48.5 / 45.0 / 46.0 | 42.2 / 45.0 / 46.0 |
| pwm-s0 / s1 / s2 | 12.9 / 19.5 / 22.6 | 1.4 / 11.4 / 19.7 |
| bwm-s0 / s1 / s2 | 31.8 / 35.8 / 32.9 | −19.3 / −20.7 / −21.5 |

The return curves show the same peak-then-collapse as gp for B-wm, so the collapse is not an artefact of the gp
metric.

## Amendment A (post hoc checkpoint selection, disclosed)
Added after the C results were seen, fixed and committed with Part 22 before any fresh flight. The rule takes the
maximum C gp over `ckpt-t*` + `ckpt-final`, breaking ties on wall_seconds and then the label. T2 reproduced the
spec §3.3 table exactly, and T8 recomputed it from `curves.csv` (9/9). The `sel` rows sit **beside** the finals above,
never in place of them, and P3/P4 stay on finals. A `sel` checkpoint's C gp is optimistic by construction; its
fresh gp is not, and P8 measures that gap.

## B-wm is not SuperMimic (spec §3.1)
B-wm is "BPTT through the frozen GRU": a deterministic policy with analytic gradients over H = 16 imagined steps, a
TD(λ) critic, and no model refit. It reproduces no paper. SuperMimic's model is an MLP whose output is the next
physical state, refitted online with H = 32. Our GRU also carries a 128-d hidden state h, so gradients flow through
h, and the policy can exploit a channel with no physical meaning. Phase 12r (paused at T7) is the faithful attempt,
and its S-mlp vs S-gru arms are the causal test.

## D1: hidden-state drift (report-only; `d1.json` readings.maha_median; fig 4)
- **P-wm control first.** P-wm's imagined h drifts about as far as B-wm's: maha_median 10.7–13.3 from t003 on,
  and 11.6 / 12.9 / 11.3 at its finals. Yet P-wm's gp does not collapse (finals 0.52 / 0.69 / 0.71). At the same
  distance B-wm has already collapsed: s0 is at 0.40 at 11.2 and 0.27 at 12.3, and s2 is at 0.15 at 12.9. Drift to
  about 11–13 is therefore not sufficient for the collapse. B-wm does go further (finals 14.7 / 14.5 / 16.2), so
  "drift beyond ~14 is harmless" is not ruled out.
- **Registered reading: weakened.** The final distance exceeds the `sel` distance in 3 of 3 B-wm seeds. The
  whole-curve Spearman between distance and C gp, however, is +0.06 / +0.23 / −0.18, negative in only 1 seed
  (≥ 2 needed). P-wm is also "weakened".
  **Limitation:** drift rises steadily while gp rises and then falls, so a whole-curve rank correlation mixes the
  two phases and can sit near 0 even if drift drove the decline. The registered rule and verdict stand.
- **Exploratory (not registered; does not override the registered result).** Restricted to points from each seed's
  peak onward, B-wm's rho is −1.00 / −1.00 / −0.75 (n 7 / 4 / 7), and P-wm's is +0.40 / −0.50 / −0.60. With n = 3–7
  and both series monotone in time, this shows co-movement, not cause. Script: `_scripts/p13/d1_postpeak.py`.
- **Reference caveat.** The real reference uses the first 100 steps of each window. If imagined rollouts reach
  later-in-flight states, part of the "drift" is that, for B-wm and P-wm alike. The comparison between them is
  unaffected.
- Sanity checks: held-out real h scores 7.36 against 7.78 for the fit half; real h plus noise scores 29.8 (4.0×).

## Figures
1. `fig1.png`: gp on C against wall-clock for all 9 runs, with T; marginal and total panels.
2. `fig2.png`: gp on C against simulator transitions, total accounting (wm arms sit at 460,564).
3. `fig3.png`: fresh S/C/T, arm means for finals and `sel`, plus gru-A and gru-B.
4. `fig4.png`: B-wm C curves with the collapse, D1 drift on a second axis, and P-wm's drift range shaded.
5. `fig5.png`: env throughput (89×) and the training wall-clock breakdown (P-wm update share 0.82).

## Deviations
- Spec §9 line references are stale: `fly_batch.sh`'s rc-0-on-refusal is at L13–14, and `pred.inc` is 11 lines.
- Calibration time is not recorded anywhere, so `overhead.json` has `"calibration": null`. It is not estimated.
- D1 reading metric: `maha_median` (pre-chosen in T6). `maha_p90` and `nn_norm_median` are in `d1.json`, not judged.
- T4: `span_gate.py` maps a manifest's `layout_offset` through its split (`SPLIT_OFFSET`). 6 of 23 manifests carry a
  range.
- T5: one mutant (gru-B optional) is equivalent, because `paired.vs_gruB` and P9 still load `fresh/gru-B`. Killed
  3/3 + 1 equivalent.
- T7: the WSL span gate ran on `~/p12-*/ ~/p13-*/` (directories only), because the plan's `~/p12-*` also matches
  loose files, which the gate rejects as missing roots. It was clean.
- T10: `curves13.json` holds all 117 T16 C flights: 111 for the 9 runs (including P-sim's `ckpt-n*`) plus phase
  12's 6-point smoke run `c/s0` under `smoke_runs`. `data_val` sums the GRU's 4 `val_sources` manifests.
- `fig2.png` x axis is log-scaled to show P-sim's early points.
