# Phase 10 — close the transformer–GRU gap: results (2026-12-02)

Spec `docs/phases/10-tf-gap/spec.md` (rev 2), plan `plan.md` (rev 2), predictions `predictions.md` Part 19
(`PRED` 13f7ad5). Scores: `artifacts/score.json` (`_scripts/p10/score10.py`, copied to `artifacts/scripts/`).

## 1. Short answer

**Neither arm closes the gap.** Both compound verdicts are **false**. Gate E0 passed, so every arm E result is
"deployable at 10 Hz" (E0 p95 95.63 ms ≤ 100 ms).

- Arm E (ensembling three `tf-small` members) rescues bad seeds: E-a beats the mean of its own members by
  45.3 successes (T1 held). But E-a and E-c each stay just over the gap limit against `gru-B` (gap 8.7 and
  10.7; the limit is ≤ 8), so T2 failed. The ensemble's result tracks its members much less than the members
  vary (T3 held).
- Arm S (selecting seeds on the closed-loop screen) has a screen that predicts the fresh span, exactly at the
  pre-registered threshold (ρ = 29/35, T4 held). But the selected seeds are not "gap closed": 5 of 9
  pairings are significant against them (3 allowed), so T5 failed.

The G-E ensemble (three GRU members, descriptive) is level with the GRU singles (gap −1.3). The best
`tf-small` ensemble is E-b (141 successes), whose members were already good single models.

## 2. Set-up and gates

- Fresh span 1400000–1400149 (150 courses), arm B (`mpc+subgoal`), every flight by `_scripts/p10/fly.sh`;
  19 flights, launched 17:53, done 19:12 (deadline 21:08 not reached; nothing skipped, `gru-ens-B` flown).
  All 19 pass `check_flight.py`, share one sorted layout list, and their summary rates match `episodes.csv`.
- **Gate E0** (T2, final after T6): E-a, 300 steps, one thread: p95 95.63 ms ≤ 100 ms → **deployable at
  10 Hz** (mean 85.98, max 100.37; margin 4.4 ms). The real E-a `ensemble.json` equals the smoke one, so no
  rerun.
- **Gate S0** (T8, spent span 1370000–1370074): screen successes of 75 at seeds 6–11 were 66, 57, 45, 63,
  52, 62. The span is 21 ≥ 10 → **holds**. S-sel = seeds 6, 9, 11; S-rest = 7, 8, 10 (frozen in `0956d0f`).
- **Early read E1** (recorded, not a gate): `ens-a-E1` 67/5/3 of 75, ≥ 52 → holds.

## 3. Flights (success / collision / timeout of 150; timeout = neither success nor collision)

| seed | `gru-B` | `tf-small` | | ensemble | S / C / T |
|---|---|---|---|---|---|
| 0 | 124 / 26 / 0 | 70 / 80 / 0 | | E-a (s0–2) | 125 / 17 / 8 |
| 1 | 132 / 18 / 0 | 54 / 95 / 1 | | E-b (s3–5) | 141 / 7 / 2 |
| 2 | 145 / 5 / 0 | 115 / 32 / 3 | | E-c (s6–8) | 123 / 20 / 7 |
| 3 | — | 144 / 6 / 0 | | G-E (GRU s0–2) | 135 / 10 / 5 |
| 4 | — | 134 / 16 / 0 | | | |
| 5 | — | 122 / 27 / 1 | | | |
| 6 | — | 129 / 21 / 0 | | | |
| 7 | — | 118 / 29 / 3 | | | |
| 8 | — | 83 / 65 / 2 | | | |
| 9 | — | 125 / 25 / 0 | | | |
| 10 | — | 108 / 42 / 0 | | | |
| 11 | — | 107 / 42 / 1 | | | |
| **sum** | 401 / 49 / 0 | s0–5 639 / 256 / 5; s6–11 670 / 224 / 6 | | | |

Fallback reasons per flight (sums over `episodes.csv`; `fallbacks_risk` / `fallbacks_no_valid` /
`fallbacks_non_finite`): `gru-B` s0–2 10/101/0, 6/115/0, 4/35/0; `tf-small` s0–11 31/66/0, 10/399/0,
3/1354/0, 0/37/0, 2/113/0, 13/908/0, 0/52/0, 3/1597/0, 24/1305/0, 19/92/0, 17/325/0, 1/568/0; E-a 5/4109/0,
E-b 3/1192/0, E-c 2/3497/0, G-E 5/3950/0. No non-finite fallback anywhere. The ensembles have many more
"no valid candidate" fallbacks than their members; an ensemble candidate must be valid under every member.

## 4. Predictions Part 19

- **T0 (testability): held.** The gap is 27.2 successes (`gru-B` mean 133.7 vs `tf-small` s0–5 mean 106.5;
  16 needed), so T2 and T5 are testable.
- **T1 (E-a rescues bad seeds): held.** E-a 125 vs its members' mean 79.7 (70, 54, 115; 95.7 needed).
  Paired against s0: E-a-only 65 / s0-only 10, p < 0.0001 (for E-a); against s1: 76 / 5, p < 0.0001
  (for E-a). Deployable at 10 Hz (E0).
- **T2 (arm E closes the gap): failed.** E-a: gap 8.7 (> 8), 1 of 3 pairings against (GRU s2: 23 / 3,
  p < 0.001; s0 17 / 18, s1 20 / 13) → not closed. E-c: gap 10.7, 1 of 3 against (s2: 27 / 5, p < 0.001;
  s0 18 / 17, s1 21 / 12) → not closed. Both fail on the gap alone; the pairing condition (≤ 1) holds for
  both. Deployable at 10 Hz (E0).
- **T3 (spread vs the null): held.** Ensemble range 18 (E-a 125, E-b 141, E-c 123) vs null range 53.7
  (member means 79.7, 133.3, 110.0); 2 × 18 = 36 ≤ 53.7. Split bias (stated in Part 19): E-a and E-b were
  split by known quality, which inflates the null range. Deployable at 10 Hz (E0).
- **T4 (screen predicts): held, exactly at the threshold.** ρ(screen, fresh) over seeds 6–11 = 29/35 =
  0.8286 (screen 66, 57, 45, 63, 52, 62; fresh 129, 118, 83, 125, 108, 107; ranks differ only at seeds 7,
  10 and 11; Σd² = 6). The rule is ρ ≥ 29/35, decided exactly, so it holds. At Σd² = 8, ρ would be 0.771
  and T4 would fail.
- **T5 (arm S closes the gap): failed.** S-sel (6, 9, 11: 129, 125, 107) has gap 13.3 and 5 of 9 pairings
  against (3 allowed) → not closed. The margin condition alone holds: S-sel mean 120.3 ≥ S-rest mean 103.0
  + 16. Pairings against: GRU s0 vs s11 33 / 16; s1 vs s11 36 / 11; s2 vs s6 21 / 5, s9 24 / 4, s11 42 / 4.
- **T6 (descriptive, no direction).**
  - G-E vs `gru-B` singles (cross-lineage rule): "no difference shown"; gap −1.3 (G-E ahead), 0 pairings for
    G-E, 1 against (s2: 15 / 5, p 0.041).
  - E-b vs `gru-B`: gap −7.3, 0 of 3 against → would score "closed", descriptive only (s0: 6 / 23, p 0.002 for E-b). As pre-registered,
    this shows nothing about ensembling: E-b's members are already level with `gru-B` as singles (mean 133.3
    vs 133.7).
  - Arm E vs G-E (G-E successes minus each ensemble): E-a 10, E-b −6, E-c 12; arm E mean 5.3.
  - `tf-small` s6–11 vs s0–5: mean 111.7 vs 106.5; range 83–129 vs 54–144.
  - Collisions, timeouts and fallbacks: §3.
- **Ensembling closes the gap: false** (T0 held; T1 true, T2 false).
- **Screening closes the gap: false** (T0 and S0 held; T4 true, T5 false).

## 5. What this does and does not show

- It shows that a three-member `tf-small` ensemble lifts a bad set of seeds a long way (E-a +45 over its
  members), and that the ensemble result varies much less than its members' mean (T3). Ensembling buys
  robustness to seed choice.
- It does not show that ensembling reaches GRU arm B. E-a and E-c stop 8.7 and 10.7 successes short. Both
  lose significantly to GRU seed 2 (145 successes) and to no other GRU seed.
- It shows that a 75-course closed-loop screen ranks seeds 6–11 in roughly the right order on fresh courses
  (ρ = 29/35 ≈ 0.829, exactly at the ≥ 29/35 threshold). It does not show that screening finds seeds that match the GRU. The selected seeds still trail
  by 13.3, with seed 11 (107) carrying most of the significant pairings.
- `tf-small` remains strongly seed-dependent: 54 to 144 successes over twelve seeds. Only seeds 3 and 4 match
  the GRU mean on their own.
- The pass/fail lines are close: E-a misses the gap limit by 0.7, and T4 sits exactly at its threshold. A
  different 150-course span could move either verdict.
- G-E (GRU ensemble) does not improve on the GRU singles here (gap −1.3, "no difference shown").
- Ensembles fall back to "no valid candidate" far more often than single models (for example E-a 4109 vs its
  members' 66–1354). This phase does not measure what those fallbacks cost; it is worth checking before any
  larger ensemble.

## 6. Process record

- The T2 and T3 code was delegated to Qwen and accepted on the first try; T1 needed no code. Mutants were
  killed; status rows in `plan.md`.
- `score10.py`: selftest 17/17, with a known-good and a known-bad fixture per T (plus not-testable cases
  for T0 and S0, and "not flown" for G-E). Mutants all killed (in scratch `/tmp/p10-t10`): T2 on E-b instead
  of E-c, T3 margin ½ → 1, T5 without the S-rest margin, T2 testable when T0 fails, E-b members s6–8, T5
  ignoring S0. Mutants 2 and 3 edit only the scratch copy of `phase10_rules.py`; the real rules are unchanged
  since `PRED`.
- **Live smokes:** 1 (`calibrate --ensemble` + 5-course E-a flight) in T1; 2 (gate E0) in T2; 3 (E-a via
  `fly.sh`) and 4 (seed 6 single via `fly.sh`) in T6/T7; 5 (goldens at the final head: GRU equals the phase 07
  golden, 5 episodes / 471 steps; `tf-small` seed 0 equals `tfs-head-a`, 5 / 598) and 6 (the scorer refuses
  with a fake `PRED`, exit 6, nothing written; the fake without `P10_KGB` is ignored) in T10.
- `score10.py` also re-checks the frozen screen: `runs/phase10/screen/screen.json` equals the artifact copy,
  and `s_select` / `s0` on it reproduce S-sel / S-rest and S0.
- No aborted flight, no deadline drop, no refly.
