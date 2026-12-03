# Phase 11 — ensemble "no valid candidate" locks: results (2026-12-03)

Spec `docs/phases/11-ens-fallback/spec.md` (rev 2 + Decisions 2026-12-02, Q5 rev 3), plan `plan.md`,
predictions `predictions.md` Part 20 (`PRED` 3cc2a0c). Scores: `artifacts/score.json`
(`_scripts/p11/score11.py`, copied to `artifacts/scripts/`); D0 `artifacts/d0.json`; K0 `artifacts/ksel.json`.

## 1. Short answer

**The tiered quorum removes the locks, but it does not turn them into net successes at no collision cost.**
"AND aggregation causes the locks" is **true**; "relaxing aggregation removes the locks at no collision cost"
is **false** (F2 failed); so "…and closes the gap" is **false** as a compound, even though F3 held.

- All 13 AND timeouts on the fresh span are gone under Ksel (K = 1): 13 → 0, and "no valid candidate"
  fallbacks fall from 8468 to 34 (F1 held). 10 of the 13 AND timeout courses become successes, 3 become
  collisions (12 of them are locks by §3.5's ≥ 100 no-valid steps: 9 S / 3 C).
- The net success gain is only 4 (F2 needs ≥ 6.5): Ksel collides more often on courses AND already flew
  (summed collisions 37 → 46). No ensemble loses significantly to its AND flight.
- E-c, the only ensemble not already "gap closed" against `gru-B` on this span, is closed under Ksel (gap
  11.7 → 4.7; F3 held). E-a was already closed under AND on this span (gap 1.7), unlike phase 10 (8.7).
- The fallback-action comparator (fly the best-mean finite candidate, plausibility ignored) removes 14 of 15
  timeouts on the spent span against the quorum's 15. The F6 read is **inconclusive**, one timeout short of
  "movement suffices". The data cannot attribute the lock removal to member-validity aggregation rather
  than to leaving the absorbing hover.

## 2. Set-up and gates

- Fresh span 1410000–1410149 (150 courses, `--layout-offset 410000`), arm B (`mpc+subgoal`), 9 flights by
  `_scripts/p11/fly.sh` (`fly_batch.sh t10_names.txt`), one detached launch 13:24:53 → BATCH DONE 14:22:12
  (deadline 16:09:53 not reached; nothing skipped, `gru-ens` pair flown). An earlier double launch was killed
  before any output (empty dirs → `runs/phase11/aborted/`). All 9 pass `check_flight.py`, share one layout
  list, and their summary rates match `episodes.csv` (`t10_check.sh` fail=0).
- **Prefix check** (`t10_prefix.sh`, PREFIX OK): each Ksel flight equals its AND flight up to the first
  no-valid step. This is a flight-level check: only 1–2 episodes per pair reach the comparison before the
  arms diverge (E-a 2, E-c 1, G-E 2).
- **D0a** passed ×3 and **D0b** passed (E-a `n_any` ≥ 1 at 4089/4109 no-valid steps), so K0 and the fresh
  flights went ahead (T8). **K0** (spent span 1400000–1400149): K1 259/41/0 vs K2 258/42/0 → **Ksel = 1**
  (more summed successes), frozen 6fc1e27, pinned df1e64d. Early read: Ksel timeouts 0 vs AND 15.

## 3. Flights (success / collision / timeout of 150)

| flight | AND | Ksel (K = 1) | AND timeout courses → Ksel S / C / T | rescues / (rescues + no-valid) |
|---|---|---|---|---|
| E-a (`tf-small` s0–2) | 134 / 14 / 2 | 132 / 18 / 0 | 2 → 2 / 0 / 0 | 239 / 248 |
| E-c (`tf-small` s6–8) | 124 / 17 / 9 | 131 / 19 / 0 | 9 → 7 / 2 / 0 | 289 / 302 |
| G-E (GRU s0–2) | 142 / 6 / 2 | 141 / 9 / 0 | 2 → 1 / 1 / 0 | 359 / 371 |
| **sum** | 400 / 37 / 13 | 404 / 46 / 0 | 13 → 10 / 3 / 0 | |

The timeout-course column is `score.json`'s `and_lock_courses` (every AND timeout). By §3.5's lock definition
(timeout with ≥ 100 no-valid steps) E-c has 8 locks, not 9: course 1410126 timed out with 84 no-valid steps;
the 12 locks go 9 S / 3 C under Ksel.

`gru-B` singles: s0 128 / 22 / 0, s1 138 / 12 / 0, s2 141 / 9 / 0 (mean 135.7).

Fallbacks per flight (`fallbacks_risk` / `fallbacks_no_valid` / `fallbacks_non_finite`): `gru-B` s0–2 5/79/0,
0/74/0, 7/49/0; E-a AND 0/1656/0, Ksel 0/9/0; E-c AND 2/4409/0, Ksel 6/13/0; G-E AND 4/2403/0, Ksel 3/12/0.
No non-finite fallback anywhere.

## 4. Predictions Part 20

- **F0 (testability): held.** Σ AND timeouts 13 ≥ 8.
- **F1 (locks removed): held.** Σ Ksel timeouts 0 ≤ ¼ × 13; 0 for each of E-a, E-c, G-E (≤ 2); Σ Ksel
  `fallbacks_no_valid` 34 ≤ ¼ × 8468.
- **F2 (removed locks become successes): failed.** Gain 404 − 400 = 4 < ½ × 13 = 6.5 (sum clause false).
  The McNemar clause holds: no ensemble is significant with AND ahead (Ksel-only / AND-only: E-a 9 / 11,
  p 0.82; E-c 13 / 6, p 0.17; G-E 6 / 7, p 1.0).
- **F3 (gap closes): held.** Target E-c only (E-a's AND flight is already closed: gap 1.7). E-c AND gap
  11.7 → not closed; E-c Ksel gap 4.7 → closed. (E-a Ksel gap 3.7, also closed; not a target.)
- **F4 (mechanism, D0 on spent courses): held.** `n_any` ≥ 1 at E-a 4089/4109 = 0.995 and G-E
  3929/3950 = 0.995 of no-valid steps (≥ 0.8).
- **F5 (descriptive).**
  - G-E Ksel vs `gru-B` (cross-lineage rule): gap −5.3 (G-E Ksel ahead), 0 pairings against; 1 for G-E Ksel.
    G-E-Ksel-only / `gru-B`-only: s0 19 / 6 (p 0.015), s1 10 / 7 (p 0.63), s2 8 / 8 (p 1.0).
  - `fallbacks_risk` Ksel − AND: E-a 0, E-c +4, G-E −1.
  - Collisions AND → Ksel: E-a 14 → 18, E-c 17 → 19, G-E 6 → 9.
  - Rescue rate `quorum_rescues / (quorum_rescues + fallbacks_no_valid)`: 0.96, 0.96, 0.97 (§3).
  - Collisions on the AND timeout courses under Ksel: 3 of 13 (E-c 2, G-E 1).
  - D0 (spent span, T8): `lidar_low` is ≈ 93–100 % of member rejections (E-a pooled 94.9 %); `n_two` E-a 3322/4109, E-c
    1213/3497, G-E 2329/3950; E-c `n_any` 1755/3497 = 0.50; locks E-a 8, E-c 6, G-E 5.
- **F6 (comparator, spent span, E-a + E-c): inconclusive.** removed_k = 15 − 0 = 15; removed_fb = 15 − 1 =
  14. Neither 14 ≥ 15 ("movement suffices") nor 2 × 14 ≤ 15 ("favours aggregation"). FB S/C/T: E-a
  127 / 23 / 0, E-c 130 / 19 / 1 (AND 125 / 17 / 8, 123 / 20 / 7); `fallbacks_no_valid` 0 / 0,
  `fallbacks_risk` 1 / 14, `best_mean_picks` 363 / 484. FB vs AND McNemar (FB-only / AND-only): E-a 14 / 12,
  p 0.85; E-c 15 / 8, p 0.21. Caveat (Q5 rev 3): FB ignores plausibility and its candidate pool overlaps
  K1's, so "inconclusive" here means that flying the best finite candidate regardless of plausibility
  removes almost exactly as many timeouts as the quorum.
- **AND aggregation causes the locks: true** (F4 ∧ D0a).
- **Relaxing aggregation removes the locks at no collision cost: false** (F1 true, F2 false).
- **…and closes the gap: false** (compound false; F3 alone held).

## 5. What this does and does not show

- For E-a and G-E it shows that the long "no valid candidate" streaks are an aggregation effect: at 99.5 %
  of those steps at least one member accepted a candidate (F4). For E-c, which has the most locks, that
  share is only 0.50 (D0, descriptive). Accepting a candidate that one member finds valid (K = 1, only
  where AND finds none) ends every AND timeout on the fresh span (F1).
- It does not show that the quorum is free. Most AND timeout courses become successes (10 of 13), but
  the Ksel flights also collide on courses AND flew: summed collisions rise by 9, 6 of them off the timeout
  courses (24 new collisions on courses AND succeeded on, 18 AND collisions avoided). So the net gain is 4,
  not the ≥ 6.5 predicted. Ksel is not significantly worse than AND for any ensemble.
- It does not show that member-validity aggregation is what matters. Flying the best-mean finite candidate
  with plausibility ignored (FB) removes 14 of the 15 timeouts the quorum removes on the spent span, with
  similar collisions (FB 42, K1 41, AND 37). The F6 label is "inconclusive", not "movement suffices", and
  FB is not "any movement": it ignores plausibility and its candidate pool overlaps K1's (Q5 rev 3). The
  phase therefore cannot separate member-validity aggregation from flying some finite non-hover candidate.
- E-c closes the gap under Ksel on this span, but E-a's AND flight was already closed here (1.7 vs 8.7 in
  phase 10). This span is easier for the ensembles than phase 10's, so the F3 result is a single-span read.
- G-E Ksel (141) is level with or ahead of the GRU singles (one pairing significant for it). The GRU
  ensemble did not need the fix: G-E AND (142) already had only 2 timeouts.
- The prefix check confirms the flag changes nothing before the first no-valid step, but only on 1–2
  episodes per pair; it is a flight-level identity check, not a per-course one.

## 6. Process record

- Code tasks T1–T4 were delegated to Qwen and accepted on the first attempt; reviews, deviations and
  mutants are recorded in the `plan.md` status rows.
- `score11.py`: selftest 22/22 on real phase 10 data (spec §4 fixtures: F1/F2/F3/F0/F4 known-good and
  known-bad, including the synthetic McNemar-clause known-bad). Mutants killed: F1 threshold ⅓, McNemar
  direction reversed, F3 on E-b, F6 arms swapped.
- **Live smokes:** 1–3 (T1: quorum flight, prefix, refusals), 4 (T2: `validity.csv`), 7 (T6: fresh span
  generates), 8 (T3: best-mean comparator, `best_mean_picks` > 0, prefix OK), 6 (T11: the scorer refuses a
  non-ancestor and an ancestor fake `PRED`, exit 6, nothing written), 5 (T11 at the final head: see §7).
- T9's first K0 launch was session-tied and died when the paused session closed. It was relaunched detached;
  the empty output dirs are in `runs/phase11/aborted/`. T10 had one killed double launch (empty dirs). No
  flight was dropped and no completed flight was re-flown.

## 7. Gates at the final head

At `6fb62b1` (`_scripts/p11/t11_gates.sh`, `t11_static.sh`, `t11_ast.sh`):

- Full suite **743 passed** (T0 707 + 8 + 7 + 9 + 11 + 1 from T6).
- **Smoke 5 (goldens):** GRU re-flown equals `$G10/gru-B-final` (471 steps, 23 columns); `tf-small` seed 0
  equals `$G10/tfs-final` (598 steps). No-flag E-a smoke equals `~/p11-smoke/ref/ens-a` (985 steps).
- `git diff 26e10d8 --stat -- dreamnav/` = 4 files (cli, config, evaluate, planner; +178 / −22).
- `ast_same.py 3895c50`: config, evaluate and route_subgoals names same (rc 0). The plan's bare
  `observe_transition` is a method; since T1 `ast_same.py` keys methods as `Class.method`, so the bare name
  reads as missing (rc 1). `CEMPlanner.observe_transition` is the same (rc 0); known-bad `CEMPlanner.act`
  (changed this phase) → rc 1.
- `check_ranges.py data --retired data/flights` rc 0.
- Port-guard (full path): 3 findings, all in other projects (cs336, philosophical-practice), none in this
  repo; recorded, not fixed. Port grep of the phase diff: empty; known-bad fixture line matched.
