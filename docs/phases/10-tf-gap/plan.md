# Phase 10 — close the transformer–GRU gap: task plan (rev 2)

Spec: `spec.md` rev 2 (`2e9b854`), approved by the user 2026-12-02 (approval and Q1–Q3 answers recorded in
`c56813f`: Q1 fly arm E even if E0 fails, labelled a non-deployable upper bound; Q2 keep arm S; Q3 optimizer
changes stay out). Branch `yikai-tf-gap` from local main `4cda808`. Nothing is pushed; `origin` is never
touched. Rev 2 folds the adversarial plan review (ledger at the end). **Plan rev 2 (`13902ac`) approved by the user 2026-12-02; T4 threshold ρ ≥ 29/35 confirmed.** State lives in the status table below; update it in the same commit that closes a task.

## Status

| Task | What | Owner | Status |
|---|---|---|---|
| T0 | Baseline, `_scripts/p10` set-up, `qwen_run.sh` (whole-dir parking) validated, goldens at HEAD | Claude | **done** 2026-12-02. Suite at HEAD 670 passed. `qwen_run.sh` (fake delegates, all via run_in_background): good → exit 0, index empty, both dirs back; bad.sh → exit 5 naming `README.md` (fake's edit then removed by hand, tree clean); bad_runs.sh → exit 5, `created-<epoch>/runs/evil.txt` quarantined, real `runs/` back, sentinel sha256 06ecd62e… unchanged; pre-check known-bad (`dreamnav-probe` sleep) → exit 3, nothing moved; trap: TERM 2 s after parking → restore ran at once (delegate run in background + `wait`), exit 143, both dirs back, sentinel unchanged, parked dir empty. `unpark.sh`: hand-parked `runs/` → `header.inc` no-op exit 7 → unpark exit 0, `runs/` back; known-bad (parked + present) → exit 4, nothing moved. `ast_same.py` known-good (4cda808 bench_planner KEYS observation_at bench) exit 0; known-bad (100.0→100.5 in scratch clone) exit 1 `differs: bench`. Goldens: GRU head = `$G/gru-B` (5 eps, 471 steps); `tfs-head-a` = `tfs-head-b` = `$G8/tfs-B-a` (598 steps); flip known-bads fail on `success` for both. |
| T1 | **Riskiest:** transformer ensemble through `CEMPlanner` (pin tests (i)–(iii)); live smokes: real `calibrate --ensemble` E-a + 5-course E-a flight | tests + smokes Claude; code Qwen only if a test exposes a defect | **done** 2026-12-02. 3 pin tests green at HEAD with the plan's literal fixture (no fixture edit, no defect, no Qwen; `git diff 4cda808 -- dreamnav/` empty); full suite 673 = 670 + 3. Mutants (scratch `/tmp/p10-t1`): (1) 3 failed, (2) 1, (4) 1, (5) 2 in the new file; (3) survives it, killed by `test_ensemble.py::test_a_candidate_must_be_valid_under_every_member` (+ `test_nan_risk_counts_as_certain_collision`). Smoke 1 (`t1_smoke.sh`): `calibrate --ensemble` E-a exit 0 (35 s), members = s0,s1,s2 in order, risk_threshold 0.2165. E-a flight 1950000–1950004: exit 0 (87 s), 5 rows, 5/5 success, 0 collisions, 0 timeouts; summary `mpc_planner` members/threshold/calibration match (a,b = (.806,−2.783), (.856,−2.964), (.765,−2.476)); latency_mean_ms 82.1–85.1 per episode (p95 92.7–99.6) — early E0 hint only. Checker known-bad (reversed members) fails; rerun prints `exists: verified`. |
| T2 | `bench_planner.py --ensemble-config` (member paths must equal the config's); live smoke 2 = gate E0 on E-a | tests Claude, code Qwen | **done** 2026-12-02. **Deviation (step 0, `qwen_run.sh`):** T0 found that a killed delegate's grandchildren survive (a fake's `sleep 120`). Git Bash has no `setsid`, so the delegate now starts under `set -m` (own process group, PGID = its pid); `restore` always sends TERM then KILL to `-PGID` and `docker kill`s any running `qwen-bon*` container. Trap test with `fake/slow_tree.sh` (`sleep 120 &` + `sleep 121`), TERM after parking: patched → exit 143, 0 `sleep 120`/`121` left, data/ runs/ back, sentinel unchanged, parked dir empty; known-bad (pre-fix script) → 1 + 1 survivors; good fake → exit 0. Red tests committed `0ea9918`: 5 failed (AttributeError `bench_ensemble`; `unrecognized arguments: --ensemble-config`), 2 passed red-side (`test_main_without_the_flag...` as expected, and also `test_main_refuses_an_ensemble_config_with_one_world`, since argparse already exits 2 on the unknown flag; recorded). Qwen attempt 1 (run `20261202T164910-e805`): diff only `scripts/bench_planner.py`, matches Interfaces, accepted on review. 7/7 + `test_bench_planner.py` green; full suite 680 = 673 + 7; `ast_same.py 4cda808 … KEYS observation_at bench` exit 0. **Adversarial review:** no code defect; 4 test gaps, closed by Claude (no Qwen): count message pinned (`lists 3 members but 2 worlds`); a missing member path in the wrong order must raise `differ` before any load; new `test_bench_ensemble_forwards_the_seed` (seed 7 via `bench_ensemble` and `main --seed`); the printed line starts with `<config>: ensemble of 2 transformer mean`. Mutants in scratch `/tmp/p10-t2` (`_scripts/p10/t2_review_mutants.sh`), real code 8/8: count check removed → 1 failed; load all worlds before the checks → failed (FileNotFoundError); seed hard-coded 0 → failed; `args.seed` dropped in `main` → failed; plain print format → failed. The one-world refusal test went red only through argparse (unknown flag), but it is still live: without the `parser.error` guard `bench_ensemble` raises ValueError, not SystemExit. T2 now 8 tests; full suite 681 = 673 + 8 (code + tests `9b247b3`). **Gate E0 (live smoke 2, `_scripts/p10/e0.sh`, nothing else running):** `--world` = the three `members` strings of `~/p10-smoke/t1/ens-a.json` byte-identical (read from the json; checker asserts row `members` == json `members` and `risk_threshold` equal), 40 warm-up + 300 steps, one thread: one row, transformer, **p95 95.63 ms ≤ 100 ms → PASS, deployable at 10 Hz** (mean 85.98, max 100.37, over-deadline 0.33 %; margin 4.4 ms, thin). One `--world` with the flag → exit 2, nothing written. `tf-small` seed0 alone (no flag) p95 31.26 ms vs 32.80 in `runs/phase06/bench.json` (ratio 0.953, within ±20 %). Checker known-bad (reversed members) exit 1; rerun prints `exists:` and re-verifies. `bench-e0.json` → `docs/phases/10-tf-gap/artifacts/`. T6 re-checks the real E-a json against the smoke json (a rerun replaces this E0). |
| T3 | `scripts/phase10_rules.py` (gap sign, gap closed, T0–T5, Spearman, screen, compound); M1 fixtures on real phase 08 flights | tests + M1 run Claude, code Qwen | **done** 2026-12-02. Red tests `235cadb` (19 failed, FileNotFoundError). Qwen attempt 1 (run `20261202T170045-56cd`): new `scripts/phase10_rules.py` only (202 lines), reviewed against Interfaces (sign GRU − arm, Fraction means, `k = len(arm)`, average ranks, exact ρ ≥ 29/35, three-valued compound); harmless extras: `import math` local to `spearman`, `s_select` refuses ≠ 6 seeds. 19/19 green; full suite 700 = 681 + 19. **Adversarial review:** no code defect; one test gap + missing guards, closed by Claude (no Qwen), 6 new tests (red first: 5 failed, the negative-ρ test green): negative ρ never holds (mutant dropping `num > 0` → failed in scratch `/tmp/p10-t3`, `_scripts/p10/t3_review_mutants.sh`); `compound` refuses non-bool parts (`numpy.bool_`, dict); `t4` computes `spearman_parts` first: an all-equal vector → `rho` None, `holds` False (S0 held) / None (S0 failed), ρ reported whenever defined; `t4` needs n = 6; `t1` needs singles == {0,1,2}; `t5` needs 3 + 3 disjoint seeds and checks rest's layout set. T3 now 25 tests; full suite 706 = 681 + 25 (code + tests `42eed23`). **M1 fixtures** (`_scripts/p10/m1_fixtures.py`, real phase 08 flights 1380000–1380149, 150 layouts): known-bad GRU s0–2 vs `tf-small` s0–5 gap 26.333, k 6, 18 pairings, against 9 → **not closed**; known-good vs s3–5 gap −0.333, k 3, 9 pairings, against 1 → **closed**; exit 0 (as pre-checked in the plan). Guard known-bad `--swap` exit 1. Output → `artifacts/m1-fixtures.txt`. The rule stands for Part 19. |
| T4 | Register span 1400000–1400149 | Claude | **done** 2026-12-02. Red `tests/test_phase10_ranges.py`: `KeyError: (1400000, 1400149)`. Span smoke `_scripts/p10/span_smoke.py`: 150/150 generate with a route; known-bad (`layout + 1`) AssertionError, rc 1. `register_ranges.py`: rows appended after the 1390000 rows + sentence; `check_ranges.py data --retired data/flights` exit 0; CRLF holds in both files; test green; suite 707 = 706 + 1. |
| T5 | Predictions Part 19 → `PRED` | Claude | **done** 2026-12-02. **`PRED` = `13f7ad56799dd0a04f10542af2eede56dec73689`** (`Register predictions for phase 10`; `git diff PRED~1 PRED --stat` = `predictions.md` only, +99). `_scripts/p10/add_part19.py`: set-up paragraph (span + command, every checkpoint path, ensemble memberships, screen span, gates E0/S0, E1 threshold 52, T9 drop rule, E0 result 95.63 ms p95 as provisional + the T6-rerun-replaces-it rule, spec rev 2 `2e9b854` as amended `a016af5`, rules `42eed23` + M1 numbers), then spec §4 verbatim (asserted a byte substring of the spec), then §3.3 E0/E1, §3.4 S0 bullets and the §3.6 reporting paragraph verbatim; asserted last part was 18; CRLF kept. `_scripts/p10/pred.inc` written (P10_* hook): known-good source exit 0; known-bad `P10_KGB=1 P10_FAKE_PRED=<parentless d74f030>` exit 6; fake without `P10_KGB` ignored (exit 0). `screen.py` and `score10.py` do not exist yet: PRED is hard-coded into them when written (T8, T10). |
| T6 | Train `tf-small` seeds 6–11, calibrate, 4 ensemble configs; live smoke seed 6 | Claude | **done** 2026-12-02. `_scripts/p10/train10.sh` (sources `pred.inc`; known-bad `P10_KGB=1 P10_FAKE_PRED=d74f030` → exit 6, `runs/phase10` not created) run via the Bash tool's `run_in_background` (wall 15 min 10 s, six in parallel), all rc 0. Per seed (train secs / best_val_loss / best–stopped epoch / calibrate secs): s6 621 / 0.37286 / 23–31 / 16; s7 720 / 0.37999 / 27–35 / 16; s8 814 / 0.37663 / 34–42 / 15; s9 851 / 0.37179 / 37–45 / 13; s10 711 / 0.37134 / 28–36 / 16; s11 769 / 0.37467 / 32–40 / 15. Single-model calibrated thresholds s6–11: .2570 .2324 .2398 .1379 .1682 .2191. Recipe check (`$S8/check_recipe.py` vs seed 3, `t6_post.sh`): all six `recipe OK`, stopped = best + 8; known-bad (`patience` 9) rc 1 `DIFF patience`. `ens10.sh` (`calibrate --ensemble` on `$VAL4`, checker `ens_check.py`: members in Conventions order, 0 < thr < 1): **E-a 0.216515 (35 s), E-b 0.211146 (35 s), E-c 0.239524 (35 s), G-E 0.241358 (13 s)**, all exit 0. E-a json vs `~/p10-smoke/t1/ens-a.json`: members equal, `risk_threshold` identical (0.216514588188478) → **no E0 rerun; E0 = T2's 95.63 ms p95 PASS stands (now final, not provisional)**. **Live smoke 4 (`t6_smoke.sh`, seed 6 single, 1950000–1950004):** exit 0 (27 s), 5 rows, 5/5 success, 0 collisions/timeouts, `checkpoint_sha256` = sha256 of `seed6/world-cal.pt` (7aff7b57…); latency mean 32.8–37.9 ms/ep (run while seeds 7–11 trained). Artifacts: `ensemble-{E-a,E-b,E-c,G-E}.json`, `training-tf-small-seed{6..11}.json`. |
| T7 | `fly.sh`, `check_flight.py`, `fly_batch.sh`, routing; smokes 3–4 through `fly.sh` | Claude | **done** 2026-12-02. `fly.sh` (sources `header.inc`; `pred.inc` at p09's PRED-check point; latency gate exit 9 only for single names; ensemble names add `--ensemble-config $R10/ens/<E>/ensemble.json`; `SMOKE=1` logs to `~/p10-logs/smoke-<NAME>.log`). `route_check.sh`: all 26 names of `t8_names.txt` (7) + `t9_names.txt` (19) match the literal table, `tf-small-seed12-B`/`ens-d-B`/`tf-small-seed5-SCR`/`gru-B-seed3` exit 8 → `ROUTING OK`, rc 0; known-bad (table row gru-B-seed1 → seed2 path) → 1 MISMATCH, rc 1. `check_flight.py`: known-good T1 `ens-a-flight` + three paths + smoke json rc 0; members reordered rc 1; two paths rc 1; T6 seed-6 smoke vs seed 7's path rc 1 (vs its own path rc 0). **Smokes** (`SMOKE=1 fly_batch.sh t7_smoke_names.txt`, four at a time, all rc 0, each `check_flight` OK; S/C/T, mean latency): **`ens-a-B` (spec smoke 3)** 5/0/0, 87.4 ms, `mpc_planner.members` = s0,s1,s2 in order, thr 0.2165 = E-a json; **`tf-small-seed6-B` (spec smoke 4 via `fly.sh`)** 5/0/0, 30.2 ms (outcome columns identical to T6's smoke); `gru-ens-B` 4/1/0, 57.9 ms, thr 0.2414; `tf-small-seed0-B` 4/1/0; `gru-B-seed0` 3/2/0. Batch rerun → all five `done` (skip path). Refusals (`t7_refusals.sh`): existing output 3, dirty `scripts/` (untracked probe, removed) 5, fake `PRED` 6, nothing written. Scripts → `artifacts/scripts/`. |
| T8 | Screen (6 singles) + early read E1 on 1370000–1370074; S0, S-sel frozen | Claude | **done** 2026-12-02. `fly_batch.sh t8_names.txt` (Bash `run_in_background`) 17:37–17:53, 7/7 rc 0, nothing skipped or aborted; `t8_screen.sh`: all 7 `check_flight.py` OK (E1 with `--ensemble-config`, members=3). `screen.py` (PRED hard-coded): known-bads one dir missing (seed 9) exit 4, phase 07 reference read as seeds 0,1,1 → mean 97/3 ≠ 133/3 exit 4, fake `PRED` exit 6, kgb wrote nothing; `P10_REF_SEEDS` without `P10_KGB` ignored (output identical to the real run). Reference seeds 0,1,2 = 39/29/65, mean 133/3 ✓. **Screen S/C/T (75):** s6 66/9/0, s7 57/18/0, s8 45/29/1, s9 63/12/0, s10 52/23/0, s11 62/13/0. **S0** span 21 → holds. **S-sel [6, 9, 11], S-rest [7, 8, 10].** **E1** `ens-a-E1` 67/5/3 ≥ 52 → holds. `$R10/screen/screen.json` = `artifacts/screen.json`; frozen by this commit. |
| T9 | Fresh flights on 1400000–1400149 (19) | Claude | **done** 2026-12-02. Launched 17:53:25 (`fly_batch.sh t9_names.txt`, Bash `run_in_background`), **deadline 21:08:25**; BATCH DONE 19:12:33, 19/19 rc 0, nothing skipped, aborted or dropped (`gru-ens-B` flown). `t9_check.sh` (p10: `check_flight.py` with `--ensemble-config` for the 4 ensembles, then `t9_check.py`, which adds fallback sums): known-good T8 names fail=0; known-bads smoke dir (other layouts) rc 1, flipped success rate mismatch rc 1. Real: all 19 `flight OK`, one sorted layout list, rates match, fail=0. S/C/T (fb_risk/fb_no_valid/fb_non_finite): ens-a-B 125/17/8 (5/4109/0); ens-c-B 123/20/7 (2/3497/0); ens-b-B 141/7/2 (3/1192/0); gru-B-seed0 124/26/0 (10/101/0); seed1 132/18/0 (6/115/0); seed2 145/5/0 (4/35/0); tf-small-seed0-B 70/80/0 (31/66/0); s1 54/95/1 (10/399/0); s2 115/32/3 (3/1354/0); s3 144/6/0 (0/37/0); s4 134/16/0 (2/113/0); s5 122/27/1 (13/908/0); s6 129/21/0 (0/52/0); s7 118/29/3 (3/1597/0); s8 83/65/2 (24/1305/0); s9 125/25/0 (19/92/0); s10 108/42/0 (17/325/0); s11 107/42/1 (1/568/0); gru-ens-B 135/10/5 (5/3950/0). Unscored (T10). |
| T10 | `score10.py`, `results.md`, Part 19 outcomes, final gates, smokes 5–6 | Claude | **done** 2026-12-02. `score10.py` (PRED hard-coded; wires flights into `phase10_rules.py`, rules unchanged; also re-checks the frozen screen: run copy = artifact, `s_select`/`s0` reproduce S-sel/S0): `--selftest` 17/17 (known-good + known-bad per T, T0/S0 not-testable cases, G-E not flown); mutants in scratch `/tmp/p10-t10` (`t10_mutants.py`) 6/6 killed: T2 on E-b, T3 margin ½ → 1, T5 without S-rest margin (2–3 edit the scratch rules copy only), T2 testable when T0 fails, E-b members s6–8, T5 ignoring S0. **Spec smoke 6:** `P10_KGB=1 P10_FAKE_PRED=d74f030` → exit 6, nothing written; fake without `P10_KGB` ignored (exit 0). **Outcomes:** T0 held (gap 27.2); T1 held (E-a 125 vs 79.7, 65/10 and 76/5); T2 **failed** (E-a gap 8.7, E-c 10.7, 1 of 3 against each); T3 held (18 vs 53.7); T4 held (ρ = 29/35 exactly); T5 **failed** (gap 13.3, 5 of 9 against; margin 120.3 ≥ 103 + 16 holds); compounds: ensembling **false**, screening **false**; T6 G-E "no difference shown" (gap −1.3), E-b closed (gap −7.3); E results labelled deployable (E0 95.63 ms). `results.md`, `artifacts/score.json`, Part 19 outcomes (+22 lines, CRLF kept). **Gates (`t10_gates.sh`):** suite 707 passed; **spec smoke 5** `$G10/gru-B-final` equals `$G/gru-B` (5 ep / 471 steps), `$G10/tfs-final` equals `tfs-head-a` (5 / 598); `git diff 4cda808 -- dreamnav/` empty; `ast_same.py … KEYS observation_at bench` exit 0; `check_ranges` exit 0; port-guard 3 findings, none here (cs336, philosophical-practice); status clean except `?? .claude/`. Scripts → `artifacts/scripts/`. |

## Order and drop rule

T0 → T1 → T2 → T3 → T4 → T5 → T6 → T7 → T8 → T9 → T10, then merge to local main and handoff (outside
this plan).

- **T1 is riskiest:** no `TransformerWorldModel` ensemble has ever flown; if member hidden states mix or the
  scores are not the member mean, every arm E number is wrong. Its live smokes run the real
  `calibrate --ensemble` and a real 5-course E-a flight in the task, before any other work.
- T2 next: gate E0 (latency) only labels results (Q1) but is the deployability claim; it runs as soon as
  the bench can.
- T3 (rules + M1 fixtures on real phase 08 flights) precedes T5: Part 19 cites the rules commit, and the
  "gap closed" rule must score the known-bad "not closed" and the known-good "closed" before it is
  pre-registered (spec §4: a failing known-good revises the rule before Part 19, not after).
- T4 (span) precedes T5; T5 (`PRED`) precedes T6 (training), T8 (screen) and T9. `train10.sh`, `fly.sh`,
  `screen.py` and `score10.py` refuse (exit 6) unless `git merge-base --is-ancestor $PRED HEAD`.
- **Smoke-id exemption.** Flights on 1950000–1950004 (`--layout-offset 950000`, 5 courses) and
  calibrations written outside `runs/phase10/` (to `~/p10-smoke/`) are not evidence and may run before
  `PRED` (as phases 08/09). E0 is a latency bench, not a flight.
- **Gate outcomes are not drops.** E0 fails → arm E still flies, every E result labelled "not deployable
  at 10 Hz" (Q1). S0 fails → all six seeds still fly; T4/T5 "not testable" (spec §3.4).
- **Deadline drop (T9 only), fixed now.** Deadline = T9 launch + 3 h 15 min (spec estimate 2.5 h + 30 %),
  written into the T9 row at launch. **The only automatic drop is `gru-ens-B`** (G-E, the last name in
  `t9_names.txt`; T6 descriptive only → reported "not flown"): if it has not started at the deadline it goes
  into `_scripts/p10/skip.txt`. If any other name has not started at the deadline — including
  `tf-small-seed9..11-B` (dropping one would make T4/T5 "not testable") — the phase stops and asks the user;
  nothing else is dropped without that answer. A running flight is never killed.

## Conventions (every task)

- **Scripts.** As phase 09 "Conventions" with `p10` for `p09`. Files in
  `C:\Users\Palomar\Desktop\RL&OC\Project\_scripts\p10\`, run as
  `MSYS_NO_PATHCONV=1 wsl -e bash -c "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/<name>.sh' <args>"`.
  Python goes in script files, never inline. Every shell script starts with `source
  "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"` = phase 08 `header.inc` plus:
  ```bash
  G9=~/dreamnav-golden/p09; G10=~/dreamnav-golden/p10; R10=runs/phase10; R8W=runs/phase08/world
  S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10'; S9='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09'
  S8='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08'
  # parking guard: never train, fly or score while data/ or runs/ is parked
  for d in data runs; do
    [ -e /mnt/c/Users/Palomar/p10-parked/$d ] && { echo "p10-parked/$d exists: run _scripts/p10/unpark.sh"; exit 7; }
    [ -d $d ] || { echo "$d/ missing from the repo: run _scripts/p10/unpark.sh"; exit 7; }
  done
  ```
- **Tests are Claude's; code is Qwen's.** Claude writes the literal tests below, runs them, records the red
  line (missing attribute / unexpected keyword / missing module — not a fixture error; a fixture-plumbing
  error is fixed by Claude without touching any assertion and recorded) and commits red
  (`Add failing <x> tests`). Qwen writes the code (`Add <x>`). Claude never weakens an assertion to pass a
  diff. T1's tests are the exception: they pin existing behaviour and are expected green on arrival
  (spec §5); their failability is shown by T1's mutants. One-line commit messages, no trailers.
- **Delegation.** Only through `bash _scripts/p10/qwen_run.sh <block.md>` (Git Bash). No torch in the
  sandbox: no `verify:` lines. Qwen edits only the files its block names. After every delegation
  `git status --porcelain` lists only those files plus `?? .claude/`. A wrong diff is re-delegated once
  with a tighter block; a second failure is taken over by Claude and recorded under Deviations.
- **Parking (mutable state inside the mount).** There is no live DB. The mutable state inside
  `rl-optimal-control-project/` is all of `data/` (training/val episodes, `planned-ranges.json`,
  manifests) and all of `runs/` (every checkpoint this phase flies: `runs/phase06/world/tf-small/`,
  `runs/phase08/world/tf-small/`, `runs/world-v2-matrix/mixed+mpc-lead5/`; `runs/phase05/stopping-table.json`;
  `runs/phase06/bench.json`; phase 07/08 flights read by T3/T8; and from T6 on `runs/phase10/`). Both are
  mostly git-ignored, so a post-run `git status` cannot see damage there. `_scripts/p10/qwen_run.sh`
  therefore parks **both directories whole**, by same-volume rename (Git Bash `mv -T`) to
  `C:/Users/Palomar/p10-parked/{data,runs}` before the delegate and back after (details in T0). It refuses
  (exit 3, nothing moved) if any WSL `dreamnav` process is running. It is always launched with the Bash
  tool's `run_in_background` (a foreground timeout must not kill it mid-park); it restores from a
  `trap restore EXIT INT TERM`; every `mv` is followed by a check that its source is gone and its destination
  exists. `_scripts/p10/unpark.sh` (standalone) restores by hand after a `kill -9` or a crash; the
  `header.inc` guard (exit 7) stops every WSL script while anything is parked. The continuation-note
  convention gains a line `parked: yes/no` (yes = a delegation was in flight: run `unpark.sh` first).
  Delegation (T1 on a defect, T2, T3)
  happens before T6, so no training or flight can be running. Outside the mount and never parked:
  `~/dreamnav-golden/p10`, `~/p10-smoke`, `~/p10-logs` (WSL home), `_scripts/p10/` (outside the repo).
  `docs/phases/04-data-and-world-model/predictions.md` is tracked: any delegate edit shows in the post-run
  status check and is rejected.
- **Review and known-bads.** After each accepted diff a **separate** adversarial-review agent attacks it
  before the gates. Claude then runs the task's known-bads in a scratch copy `/tmp/p10-<task>` (never the
  shared tree); every mutant must be killed, a survivor gets a test before the task closes.
- **No `--split test`.** Evidence span 1400000–1400149 is flown only by `_scripts/p10/fly.sh` in T9; the
  spent screen span 1370000–1370074 only in T8.
- **`PRED` is hard-coded** in every p10 script that trains, flies or scores (`pred.inc`, sourced by
  `train10.sh`, `fly.sh`; repeated in `screen.py`, `score10.py`). The known-bad uses `P10_FAKE_PRED=<sha>`,
  honoured only when `P10_KGB=1` is also set, and may only make the check stricter.
- **Every guard** (`qwen_run.sh`, `ast_same.py`, `m1_fixtures.py`, `fly.sh` refusals and routing,
  `check_flight.py`, `screen.py`, `score10.py`) is validated on a known-good and a known-bad; both results go
  in the status row.
- **Long runs** (T6 training, T8, T9) are detached: `nohup setsid bash <script> <args> > ~/p10-logs/<name>.out 2>&1 &`.
- **Smokes are skip-and-verify.** Every smoke script (T0 goldens, `t1_smoke.sh`, `e0.sh`, `t6_smoke.sh`,
  T7 `SMOKE=1` flights) checks for its output first: if present it skips the run and runs the same checks
  on the existing output (printing `exists: verified` or the failure); it never overwrites. All smoke
  outputs live under `~/p10-smoke/` (never `/tmp`).
- **Cold resume.** Every output is committed or written to a path named in its task; a task finding its
  output already present reads its status row instead of rerunning. A flight directory without
  `summary.json` is aborted: move it to `$R10/aborted/<NAME>-<timestamp>`, refly, record under Deviations.
  A training directory without `training.json` is moved to `$R10/aborted/` and retrained.
- **Checkpoint paths.** GRU: `$L5/seed{0,1,2}/world-cal.pt`. `tf-small`: s0–2
  `$TF6/tf-small/seed{0,1,2}/world-cal.pt`, s3–5 `$R8W/tf-small/seed{3,4,5}/world-cal.pt`, s6–11 (new)
  `$R10/world/tf-small/seed{6..11}/world-cal.pt`. Ensemble configs (new): `$R10/ens/{E-a,E-b,E-c,G-E}/ensemble.json`
  with members E-a = s0,1,2; E-b = s3,4,5; E-c = s6,7,8 (`tf-small`); G-E = GRU s0,1,2 — always in that order.

---

## T0 — baseline and set-up (Claude)

1. `git status` clean except `?? .claude/`; HEAD is the plan commit on `yikai-tf-gap`.
2. `_scripts/p10/header.inc` (above), `pytest.sh` (as p09).
3. `_scripts/p10/qwen_run.sh` = p09's with the parking block replaced by:
   - pre-checks: index empty; `git diff --quiet HEAD -- data runs` (else exit 3);
     `wsl -d Ubuntu -- pgrep -f "dreamnav"` prints nothing (else exit 3, "a dreamnav process is running");
     `C:/Users/Palomar/p10-parked` holds no `data`/`runs` (else exit 3: a previous run did not restore).
   - park: `mkdir -p C:/Users/Palomar/p10-parked && mv -T data C:/Users/Palomar/p10-parked/data && mv -T runs C:/Users/Palomar/p10-parked/runs`;
     `[ -e data ] || [ -e runs ]` → exit 3 (after moving back whatever moved).
   - after the delegate: if `data` or `runs` exists in the mount, the delegate created it: move it to
     `C:/Users/Palomar/p10-parked/created-<epoch>/` and set bad=1; then restore with `mv -T` (never into an
     existing directory); `git reset -q -- data runs .claude`; fail (bad=1) unless `data` and `runs` exist,
     `git diff --quiet HEAD -- data runs`, the index is empty, and the sentinel
     `runs/phase06/world/tf-small/seed0/world-cal.pt` sha256 equals the value taken before parking.
   - every `mv` is followed by `[ ! -e <src> ] && [ -d <dst> ]` (else bad=1 and stop moving).
   - the restore steps live in a function `restore`, installed by `trap restore EXIT INT TERM` right after
     the pre-checks; `restore` is idempotent (moves back only what is parked) and clears the trap.
   - exit 5 on bad, else the delegate's exit code.
   `_scripts/p10/unpark.sh` (Git Bash, standalone): for each of `data`, `runs`: parked and absent from the
   repo → `mv -T` back and verify; parked **and** present → exit 4 naming it (never merges); neither parked
   → nothing. Then `git reset -q -- data runs .claude` and the sentinel/`git diff` checks as above.
   Validation with fake delegates (`QWEN_RUN_DELEGATE`), each launched with `run_in_background`: p09's
   `fake/good.sh` → exit 0, index empty, both dirs back; p09's `fake/bad.sh` → exit 5 naming its file; new
   `fake/bad_runs.sh` (creates `runs/evil.txt`) → exit 5, `created-*` quarantine holds `evil.txt`, real
   `runs/` restored, sentinel sha256 unchanged; known-bad of the pre-check: a `sleep 30` started as
   `wsl -e bash -c "exec -a dreamnav-probe sleep 30" &` → exit 3, nothing moved. **Trap:** new
   `fake/slow.sh` (`sleep 120`); once `C:/Users/Palomar/p10-parked/runs` exists, `kill -TERM` the
   `qwen_run.sh` process → both dirs back, sentinel unchanged, parked dir empty. **Unpark:** park by hand
   (`mv -T runs C:/Users/Palomar/p10-parked/runs`), confirm a `header.inc`-sourcing no-op script exits 7,
   run `unpark.sh` → exit 0 and `runs/` back; known-bad: with both `runs/` and a parked `runs` present →
   exit 4, nothing moved. Afterwards status shows only `?? .claude/` and `C:/Users/Palomar/p10-parked`
   holds no `data`/`runs`.
4. `_scripts/p10/ast_same.py <rev> <path> <name>...`: exit 0 iff for each top-level `def`/assignment
   `<name>` in `<path>`, `ast.dump` at `git show <rev>:<path>` equals the working tree's; prints the first
   differing name otherwise (exit 1). Known-good: `ast_same.py 4cda808 scripts/bench_planner.py KEYS
   observation_at bench` exit 0 now. Known-bad: the same on a copy in `/tmp/p10-t0` with `100.0` →
   `100.5` in `bench` → exit 1 naming `bench`.
5. Full suite count at HEAD (= `4cda808` code), recorded.
6. Goldens at HEAD (no other flight running): GRU `bash $S7/golden_fly.sh $G10/gru-B-head` equals
   `$G/gru-B` (`compare_golden.py`); `tf-small` s0 `bash $S8/golden_tfs.sh $G10/tfs-head-a` and
   `$G10/tfs-head-b` equal each other and `$G8/tfs-B-a` (if they differ from `$G8/tfs-B-a` only, record the
   deviation; `tfs-head-a` becomes the reference). Known-bad: a `$S8/flip_success.py` copy fails the compare.

Acceptance: all recorded in the status row; one commit (`Phase 10 T0 baseline`) touching only `plan.md`.

## T1 — transformer ensemble through `CEMPlanner` (tests + smokes Claude; Qwen only on a defect) — riskiest

### Interfaces (existing; nothing new unless a test fails)

```python
# dreamnav/planner.py
class CEMPlanner:
    def __init__(self, model, env_config, config=None, seed=0, calibration=None, risk_threshold=None,
                 disagreement_weight=0.0): ...   # model: one model or a list; self.models, self.hiddens (list),
                                                 # self.calibration (list of (a, b)), self.risk_threshold
    def observe_transition(self, observation, action, goal_changed=False): ...  # steps every member on its own hidden
    def _rollout(self, observation, actions):  # -> (score [n], predictions of member 0, mean risks)
        ...                                     # score = member mean; -inf unless valid under every member
# dreamnav/model.py
class TransformerWorldModel: ...   # step(obs, act, hidden) -> (prediction, collision, hidden);
                                   # hidden = (tokens [1, L, d_model], [(keys, values) per block]), L <= context
```
CLI used by the smokes (existing): `python -m dreamnav calibrate --ensemble W1 W2 W3 --data <dirs> --output
<json>` writes `{"members": [...], "risk_threshold": float, ...}`; `python -m dreamnav evaluate ... --world
W1 W2 W3 --ensemble-config <json>`; `summary.json["mpc_planner"]` = `{"members", "calibration",
"risk_threshold", "uncalibrated", "disagreement_weight"}`.

### Tests (literal; Claude commits these, expected green): `tests/test_phase10_ensemble.py`

```python
import numpy as np
import torch

from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.model import TransformerWorldModel
from dreamnav.planner import CEMPlanner

TINY = dict(d_model=16, layers=2, heads=2, feedforward=32, context=8)
SMALL = dict(horizon=4, candidates=16, elites=4, iterations=2)
STEPS = 40                                                       # > 32 and > context: the window has rolled


def make(seed):
    torch.manual_seed(seed)
    model = TransformerWorldModel(mean=np.linspace(-.5, .5, 44), std=np.linspace(.5, 2., 44), lead_steps=5, **TINY)
    with torch.no_grad():
        model.delta.weight.normal_(std=.02)
        model.collision.weight.mul_(8)
        model.lead.weight.mul_(8)
    return model.eval()


def history(steps=STEPS, seed=7):
    rng = np.random.default_rng(seed)
    observations = rng.normal(size=(steps, 44)).astype(np.float32)
    observations[:, :32] = rng.uniform(1, 4, (steps, 32))         # plausible ranges: candidates stay valid
    return observations, rng.uniform(-1, 1, (steps, 4)).astype(np.float32)


def observed(models, calibration=None):
    planner = CEMPlanner(models, EnvConfig(), MPCConfig(**SMALL), seed=0, calibration=calibration)
    for obs, act in zip(*history()):
        planner.observe_transition(obs, act)
    return planner


def same_state(hidden, reference):
    tokens, caches = hidden
    ref_tokens, ref_caches = reference
    return torch.equal(tokens, ref_tokens) and len(caches) == len(ref_caches) and all(
        torch.equal(k, rk) and torch.equal(v, rv) for (k, v), (rk, rv) in zip(caches, ref_caches))


def candidates():
    return torch.randn((16, SMALL["horizon"], 4), generator=torch.Generator().manual_seed(1)).clamp(-1, 1)


def last_observation():
    return torch.as_tensor(history()[0][-1])


def test_member_states_stay_separate_past_the_context():
    torch.set_num_threads(1)
    first, second = make(1), make(2)
    both = observed([first, second])
    alone_first, alone_second = observed(first), observed(second)
    assert both.hiddens[0][0].shape[1] == TINY["context"]       # the window is full and has rolled
    assert same_state(both.hiddens[0], alone_first.hiddens[0])
    assert same_state(both.hiddens[1], alone_second.hiddens[0])
    assert not torch.equal(both.hiddens[0][0], both.hiddens[1][0])


def test_two_member_scores_are_the_mean_of_each_member_alone():
    torch.set_num_threads(1)
    first, second = make(1), make(2)
    obs, actions = last_observation(), candidates()
    with torch.inference_mode():
        s1, p1, r1 = observed(first)._rollout(obs, actions)
        s2, p2, r2 = observed(second)._rollout(obs, actions)
        score, predictions, risks = observed([first, second])._rollout(obs, actions)
    finite = torch.isfinite(s1) & torch.isfinite(s2)
    assert finite.sum() >= 4                                     # fixture check: enough candidates valid under both
    assert not torch.allclose(score[finite], s1[finite]) and not torch.allclose(score[finite], s2[finite])
    assert torch.allclose(score[finite], (s1[finite] + s2[finite]) / 2, rtol=0, atol=1e-6)
    assert torch.isneginf(score[~finite]).all()                  # valid only if valid under every member
    assert torch.allclose(risks, (r1 + r2) / 2, rtol=0, atol=1e-6)
    assert torch.equal(predictions, p1)                          # member 0's forecasts are the ones returned


def test_each_member_is_scored_with_its_own_calibration():
    torch.set_num_threads(1)
    first, second = make(1), make(2)
    obs, actions = last_observation(), candidates()
    with torch.inference_mode():
        _, _, r1 = observed(first, [(1.5, -.2)])._rollout(obs, actions)
        _, _, r2 = observed(second, [(.5, .3)])._rollout(obs, actions)
        _, _, risks = observed([first, second], [(1.5, -.2), (.5, .3)])._rollout(obs, actions)
        _, _, swapped = observed([first, second], [(.5, .3), (1.5, -.2)])._rollout(obs, actions)
    assert torch.allclose(risks, (r1 + r2) / 2, rtol=0, atol=1e-6)
    assert not torch.allclose(swapped, risks)
```

Run: 3 tests; verified by the plan review and again while folding rev 2 (3 passed at HEAD in WSL with
this fixture: `delta.weight` std .02, ranges uniform 1–4 m). If all pass at HEAD, commit `Add transformer
ensemble tests` (no code change; spec §5's `git diff 4cda808 -- dreamnav/` stays empty). **A fixture
failure is never a planner defect:** if an assertion fails because of the fixture (e.g. too few valid
candidates), Claude makes fixture-only edits (inputs, weights, seeds) and records them; nothing is routed to
Qwen. Only an assertion that fails with a sound fixture (states mix, score ≠ mean) is the defect the spec
allows: commit the tests red, record the red line, and delegate.

### Delegation block (to Qwen; only on a defect)

Files: `dreamnav/planner.py` (`CEMPlanner.observe_transition`, `CEMPlanner._rollout` only) or
`dreamnav/model.py` (`TransformerWorldModel.step` only) — whichever the failing assertion names; the
Interfaces block verbatim; "make `tests/test_phase10_ensemble.py` pass without changing any GRU code
path; do not touch `tests/`". Acceptance then adds: `tests/test_ensemble.py` and
`tests/test_transformer_planner.py` unchanged and green; the T0 goldens (GRU, `tf-small` s0) re-flown and
byte-identical.

### Acceptance

- 3 new tests pass; full suite = T0 + 3.
- **Live smoke (spec smoke 1, real data, in this task):** `_scripts/p10/t1_smoke.sh` runs
  `$PY -m dreamnav calibrate --ensemble $TF6/tf-small/seed0/world-cal.pt $TF6/tf-small/seed1/world-cal.pt
  $TF6/tf-small/seed2/world-cal.pt --data $VAL4 --output ~/p10-smoke/t1/ens-a.json`: exit 0; `members`
  lists the three paths in that order; `0 < risk_threshold < 1`.
- **Live smoke (E-a flight, 5 courses, exempt):** the same script then runs
  `$PY -m dreamnav evaluate --scenario challenge --controllers mpc+subgoal --world <the three paths>
  --ensemble-config ~/p10-smoke/t1/ens-a.json --stop-table $ST --step-log --split val --layout-offset 950000
  --episodes 5 --seed 0 --output ~/p10-smoke/t1/ens-a-flight`: exit 0; `episodes.csv` has 5 rows on
  1950000–1950004; `summary.json["mpc_planner"]["members"]` = the three paths,
  `["risk_threshold"]` = the json's, `["calibration"]` = the three members' `(collision_a, collision_b)`;
  `latency_mean_ms` per episode recorded (an early E0 hint, not E0). Both recorded in the row.

### Known-bads (Claude, `/tmp/p10-t1`, mutating a copy of `dreamnav/planner.py`)

(1) `observe_transition` passes `self.hiddens[0]` to every member; (2) `score = scores[0]`; (3) `valid =
valids[0]` (no AND over members); (4) `zip(self.models, self.hiddens, reversed(self.calibration))`;
(5) risks of member 0 only. (1), (2), (4), (5) must fail a test in `tests/test_phase10_ensemble.py`
(checked while folding rev 2: 3, 1, 1 and 2 failures). (3) survives the new file (every candidate is valid
under both members in this fixture) and is killed by
`tests/test_ensemble.py::test_a_candidate_must_be_valid_under_every_member` (shared code path); run both
files for it.

## T2 — `bench_planner.py --ensemble-config` (tests Claude, code Qwen)

### Interfaces

```python
# scripts/bench_planner.py  (KEYS, observation_at, bench: unchanged, byte-for-byte at the AST level)
ENSEMBLE_KEYS = KEYS + ("members", "ensemble_config", "risk_threshold")

def bench_ensemble(worlds, ensemble_config, warmup=40, steps=300, seed=0):
    """One CEMPlanner over all members, timed exactly as bench() times one model.
    len(worlds) < 2 -> ValueError("--ensemble-config needs at least 2 --world entries").
    config = json.loads(Path(ensemble_config).read_text());
    len(config["members"]) != len(worlds) -> ValueError(f"ensemble config lists {len(config['members'])} members but {len(worlds)} worlds were given");
    then [str(w) for w in worlds] != config["members"] -> ValueError("--world paths differ from the ensemble config members (same paths, same order)").
    torch.set_num_threads(1); models, metadata = each load_world_model(world), in order;
    calibration = [checkpoint_calibration(m)[:2] for m in metadata];
    threshold = float(config["risk_threshold"]);
    planner = CEMPlanner(models, EnvConfig(**metadata[0]["env_config"]), MPCConfig(), seed,
                         calibration=calibration, risk_threshold=threshold).
    Warm-up and timing loop: a verbatim copy of bench()'s.
    Returns a dict with keys in ENSEMBLE_KEYS order: "world" = str(ensemble_config);
    "architecture" = the common metadata.get("architecture", "gru") if all members share it, else "mixed";
    "parameters" = sum over members of the parameter counts; "members" = [str(w) for w in worlds];
    "ensemble_config" = str(ensemble_config); "risk_threshold" = threshold; the timing keys as bench()."""

def main(argv=None):
    """Adds parser.add_argument("--ensemble-config"). When it is given:
    len(args.world) < 2 -> parser.error("--ensemble-config needs at least 2 --world entries") (exit 2, nothing written);
    else results = [bench_ensemble(args.world, args.ensemble_config, args.warmup, args.steps, args.seed)] and one line
    is printed: f"{r['world']}: ensemble of {len(r['members'])} {r['architecture']} mean {r['mean_ms']:.1f} ms, p95 {r['p95_ms']:.1f} ms, max {r['max_ms']:.1f} ms".
    Without it: the existing loop, unchanged. save_json(args.output, results) in both cases; return 0."""
```

### Tests (literal; Claude commits these red): `tests/test_phase10_bench.py`

```python
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

import dreamnav.planner
from dreamnav.config import EnvConfig
from dreamnav.model import GRUWorldModel, TransformerWorldModel

TINY = dict(d_model=16, layers=1, heads=2, feedforward=32, context=16)   # context must exceed MPCConfig().horizon (10)


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worlds(tmp_path):
    torch.manual_seed(0)
    base = {"env_config": asdict(EnvConfig()), "train_layout_ids": [0], "val_layout_ids": [1_000_000]}
    torch.save(base | {"model": GRUWorldModel().state_dict()}, tmp_path / "gru.pt")
    for name, a, b, threshold in (("tf1", 1.5, -.2, .7), ("tf2", .5, .3, .6)):
        torch.save(base | {"model": TransformerWorldModel(**TINY).state_dict(), "architecture": "transformer",
                           "model_config": TINY, "collision_a": a, "collision_b": b, "risk_threshold": threshold},
                   tmp_path / f"{name}.pt")
    return tmp_path / "gru.pt", tmp_path / "tf1.pt", tmp_path / "tf2.pt"


def ensemble(tmp_path, members, threshold=.42):
    path = tmp_path / "ensemble.json"
    path.write_text(json.dumps({"members": [str(m) for m in members], "risk_threshold": threshold}))
    return path


def recording(monkeypatch):
    seen = {"act": [], "observe": 0}
    act, observe = dreamnav.planner.CEMPlanner.act, dreamnav.planner.CEMPlanner.observe_transition

    def recording_act(self, observation):
        seen["act"].append((len(self.models), list(self.calibration), self.risk_threshold))
        return act(self, observation)

    def counting_observe(self, observation, action, goal_changed=False):
        seen["observe"] += 1
        return observe(self, observation, action, goal_changed)

    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "act", recording_act)
    monkeypatch.setattr(dreamnav.planner.CEMPlanner, "observe_transition", counting_observe)
    return seen


def test_bench_ensemble_plans_once_over_every_member(tmp_path, monkeypatch):
    module = load("bench_planner")
    _, tf1, tf2 = worlds(tmp_path)
    config = ensemble(tmp_path, [tf1, tf2])
    seen = recording(monkeypatch)
    torch.set_num_threads(2)                                     # bench_ensemble must set it back to 1 itself
    result = module.bench_ensemble([tf1, tf2], config, warmup=2, steps=3)
    assert seen["act"] == [(2, [(1.5, -.2), (.5, .3)], .42)] * 3
    assert seen["observe"] == 5
    assert module.ENSEMBLE_KEYS == module.KEYS + ("members", "ensemble_config", "risk_threshold")
    assert tuple(result) == module.ENSEMBLE_KEYS
    assert result["world"] == str(config) and result["ensemble_config"] == str(config)
    assert result["members"] == [str(tf1), str(tf2)] and result["risk_threshold"] == .42
    assert result["architecture"] == "transformer" and result["warmup"] == 2 and result["steps"] == 3
    assert result["parameters"] == 2 * sum(p.numel() for p in TransformerWorldModel(**TINY).parameters())
    assert result["deadline_ms"] == 100.0 and 0 < result["mean_ms"] <= result["max_ms"]
    assert result["p95_ms"] <= result["max_ms"]
    assert result["mean_ms"] == pytest.approx(result["act_mean_ms"] + result["observe_mean_ms"])
    assert torch.get_num_threads() == 1


def test_bench_ensemble_names_a_mixed_architecture(tmp_path):
    module = load("bench_planner")
    gru, tf1, _ = worlds(tmp_path)
    result = module.bench_ensemble([gru, tf1], ensemble(tmp_path, [gru, tf1]), warmup=1, steps=1)
    assert result["architecture"] == "mixed"
    assert result["parameters"] == (sum(p.numel() for p in GRUWorldModel().parameters())
                                    + sum(p.numel() for p in TransformerWorldModel(**TINY).parameters()))


def test_bench_ensemble_refuses_one_member_and_a_member_count_mismatch(tmp_path):
    module = load("bench_planner")
    _, tf1, tf2 = worlds(tmp_path)
    with pytest.raises(ValueError, match="at least 2"):
        module.bench_ensemble([tf1], ensemble(tmp_path, [tf1]), warmup=1, steps=1)
    with pytest.raises(ValueError, match="members"):
        module.bench_ensemble([tf1, tf2], ensemble(tmp_path, [tf1, tf2, tf1]), warmup=1, steps=1)


def test_bench_ensemble_refuses_worlds_that_are_not_the_config_members(tmp_path):
    module = load("bench_planner")
    gru, tf1, tf2 = worlds(tmp_path)
    with pytest.raises(ValueError, match="differ"):
        module.bench_ensemble([tf1, tf2], ensemble(tmp_path, [tf2, tf1]), warmup=1, steps=1)
    with pytest.raises(ValueError, match="differ"):
        module.bench_ensemble([tf1, tf2], ensemble(tmp_path, [gru, tf2]), warmup=1, steps=1)


def test_main_with_an_ensemble_config_writes_one_row(tmp_path, capsys):
    module = load("bench_planner")
    _, tf1, tf2 = worlds(tmp_path)
    config = ensemble(tmp_path, [tf1, tf2])
    assert module.main(["--world", str(tf1), str(tf2), "--ensemble-config", str(config), "--warmup", "1",
                        "--steps", "2", "--output", str(tmp_path / "bench.json")]) == 0
    saved = json.loads((tmp_path / "bench.json").read_text())
    assert len(saved) == 1 and tuple(saved[0]) == module.ENSEMBLE_KEYS
    assert saved[0]["members"] == [str(tf1), str(tf2)] and (saved[0]["warmup"], saved[0]["steps"]) == (1, 2)
    assert len(capsys.readouterr().out.strip().splitlines()) == 1


def test_main_refuses_an_ensemble_config_with_one_world(tmp_path):
    module = load("bench_planner")
    _, tf1, _ = worlds(tmp_path)
    with pytest.raises(SystemExit) as raised:
        module.main(["--world", str(tf1), "--ensemble-config", str(ensemble(tmp_path, [tf1])),
                     "--output", str(tmp_path / "bench.json")])
    assert raised.value.code != 0
    assert not (tmp_path / "bench.json").exists()


def test_main_without_the_flag_keeps_one_plain_row_per_world(tmp_path):
    module = load("bench_planner")
    gru, tf1, tf2 = worlds(tmp_path)
    assert module.main(["--world", str(gru), str(tf1), str(tf2), "--warmup", "1", "--steps", "1",
                        "--output", str(tmp_path / "bench.json")]) == 0
    saved = json.loads((tmp_path / "bench.json").read_text())
    assert [tuple(row) for row in saved] == [module.KEYS] * 3
    assert [row["world"] for row in saved] == [str(gru), str(tf1), str(tf2)]
```

Red line expected: `AttributeError: ... no attribute 'bench_ensemble'` / `'ENSEMBLE_KEYS'` and an
`unrecognized arguments: --ensemble-config` SystemExit (the last test may pass red-side: recorded).

### Delegation block (to Qwen)

File: `scripts/bench_planner.py` only. The Interfaces block verbatim, plus: add `import json` and
`from pathlib import Path`; place `ENSEMBLE_KEYS` right after `KEYS`; place `bench_ensemble` right after
`bench`; copy `bench`'s loop text (from `zeros = ...` to the `times = ...` line) into `bench_ensemble`
unchanged; do not edit `KEYS`, `observation_at` or `bench`; do not touch `tests/`.

### Acceptance

- 7 new tests pass; existing `tests/test_bench_planner.py` unchanged and green; full suite = T1 + 7.
- `ast_same.py 4cda808 scripts/bench_planner.py KEYS observation_at bench` exit 0 (bench untouched).
- **Live smoke 2 = gate E0 (real, in this task, nothing else running):** `_scripts/p10/e0.sh` runs
  `$PY scripts/bench_planner.py --world <E-a three paths> --ensemble-config ~/p10-smoke/t1/ens-a.json
  --output ~/p10-smoke/t2/bench-e0.json` (300 steps, one thread): one row, p95 recorded; then the same with one
  `--world` exits non-zero and writes nothing; then `--world $TF6/tf-small/seed0/world-cal.pt` alone
  (no flag) → p95 within ±20 % of its row in `runs/phase06/bench.json` (recorded; outside ±20 % → rerun
  once, then record as noise/deviation). **E0 verdict** into the row: p95 ≤ 100 ms deployable, else every
  E result is labelled "not deployable at 10 Hz" (Q1). `bench-e0.json` copied to
  `docs/phases/10-tf-gap/artifacts/`. T6 re-checks that the real E-a `ensemble.json` matches the smoke json
  (`members`, `risk_threshold`); a mismatch reruns E0 on the real one, and **that rerun replaces this E0**
  (pre-registered in Part 19).

### Known-bads (Claude, `/tmp/p10-t2`)

(1) member 0's calibration for every member; (2) threshold from member 0's checkpoint, not the json;
(3) `CEMPlanner(models[0], ...)`; (4) architecture of member 0 always; (5) parameters of member 0 only;
(6) member-count check removed; (6b) member-path check removed; (7) `main` benches a 1-world ensemble without error; (8) `main` with the
flag writes one plain row per world; (9) `torch.set_num_threads(1)` dropped. Each must fail a test.

## T3 — `scripts/phase10_rules.py` and the M1 fixtures (tests Claude, code Qwen; M1 run Claude)

### Interfaces

```python
"""Phase 10 pre-registered decision rules (spec §4). Success maps: dict seed -> {layout_id: bool}.
A single flight is passed as its own map {layout_id: bool} where named so."""
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_compare import mcnemar_exact  # noqa: E402
from phase08_rules import cross_pairings  # noqa: E402

def gap_successes(base, arm) -> Fraction:
    """mean base successes - mean arm successes, exact (Fraction(total, seeds) each). Positive = arm behind."""

def gap_closed(base, arm) -> dict:
    """k = len(arm); r = cross_pairings(base, arm); gap = gap_successes(base, arm);
    assert abs(r["gap"] + float(gap)) < 1e-9  (cross_pairings' gap is arm - base: the sign check);
    returns {"gap": float(gap), "k": k, "pairings": len(r["pairings"]), "against": r["significant_against_arm"],
             "closed": gap <= 8 and against <= k}   (gap compared as a Fraction)."""

def t0(base, tfs) -> dict:
    """{"gap": float, "holds": gap_successes(base, tfs) >= 16}."""

def t1(ea, singles) -> dict:
    """ea: one map; singles: {0: map, 1: map, 2: map}. ValueError if any layout set differs.
    mean = Fraction(sum of the three single counts, 3); for s in (0, 1): ea_only = layouts ea True and single False,
    single_only = the reverse, p = mcnemar_exact(ea_only, single_only), win = p < 0.05 and ea_only > single_only.
    returns {"ea": int, "singles_mean": float(mean), "pairs": {0: {"ea_only", "single_only", "p", "win"}, 1: {...}},
             "holds": count(ea) >= mean + 16 and both wins}."""

def t2(base, ea, ec) -> dict:
    """{"E-a": gap_closed(base, {0: ea}), "E-c": gap_closed(base, {0: ec}), "holds": both "closed"}."""

def t3(ensembles, member_means) -> dict:
    """ensembles: {"E-a": int, "E-b": int, "E-c": int}; member_means: same keys -> Fraction. ValueError unless
    both key sets are exactly {"E-a", "E-b", "E-c"}. ens_range = max - min of ensembles; null_range = max - min of
    member_means (Fraction). returns {"ens_range": float, "null_range": float, "holds": 2 * ens_range <= null_range}."""

def spearman_parts(x, y) -> tuple:
    """Average ranks as Fractions (ties share the mean of their 1-based positions); returns exact
    (num, sxx, syy) = (sum((a - ma) * (b - mb)), sum((a - ma) ** 2), sum((b - mb) ** 2)) as Fractions.
    ValueError if len(x) != len(y) or len(x) < 3."""

def spearman(x, y) -> float:
    """float(num) / math.sqrt(float(sxx * syy)) from spearman_parts (reported value only)."""

def s_select(screen) -> tuple:
    """screen: {seed: (successes, collisions)}, exactly 6 seeds. Order by (-successes, collisions, seed);
    returns (sorted(first three seeds), sorted(other three))."""

def s0(screen_successes) -> dict:
    """screen_successes: {seed: int}. {"span": max - min, "holds": span >= 10}."""

def t4(screen_successes, fresh_successes, s0_holds) -> dict:
    """ValueError unless the two key sets are equal; seeds paired in sorted order.
    RHO = Fraction(29, 35) (exact one-sided 5 % critical value at n = 6, p = 0.029; spec correction pending, see
    ledger M1). holds = rho >= RHO decided exactly: num > 0 and num * num >= RHO * RHO * sxx * syy.
    {"rho": spearman(...), "holds": None if not s0_holds else holds}."""

def t5(base, sel, rest) -> dict:
    """sel, rest: {seed: map}, three seeds each. {"closed": gap_closed(base, sel),
    "sel_mean": float, "rest_mean": float, "holds": closed["closed"] and Fraction(sel mean) >= Fraction(rest mean) + 16}."""

def compound(t0, gate, parts) -> str:
    """"not testable" if not t0 or not gate; else ValueError if any part is None; "true" if all parts True; else "false"."""
```

`score10.py` (T10), not this module, labels T2/T5 "not testable" when T0 fails and T4 when S0 fails.

### Tests (literal; Claude commits these red): `tests/test_phase10_rules.py`

```python
import importlib.util
from fractions import Fraction
from pathlib import Path

import pytest


def load():
    spec = importlib.util.spec_from_file_location("phase10_rules", Path(__file__).parents[1] / "scripts/phase10_rules.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LAYOUTS = range(1400000, 1400150)


def smap(ok):
    ok = {1400000 + i for i in ok}
    return {layout: layout in ok for layout in LAYOUTS}


GRU = {0: smap(range(100)), 1: smap(range(100)), 2: smap(range(100))}


def test_gap_is_gru_minus_arm_in_successes():
    rules = load()
    assert rules.gap_successes(GRU, {0: smap(range(90))}) == Fraction(10)
    assert rules.gap_successes(GRU, {0: smap(range(90)), 1: smap(range(91))}) == Fraction(19, 2)
    assert rules.gap_successes(GRU, {0: smap(range(110))}) == Fraction(-10)
    result = rules.gap_closed(GRU, {0: smap(range(90))})
    assert result["gap"] == 10.0 and result["closed"] is False


def test_gap_closed_at_exactly_8_without_significance():
    rules = load()
    arm = {0: smap(range(12, 104))}                     # 92: base_only 12, arm_only 4, p = 0.077
    assert rules.gap_closed(GRU, arm) == {"gap": 8.0, "k": 1, "pairings": 3, "against": 0, "closed": True}


def test_gap_of_9_is_not_closed():
    rules = load()
    arm = {0: smap(range(20, 111))}                     # 91: base_only 20, arm_only 11, p = 0.15
    result = rules.gap_closed(GRU, arm)
    assert result["gap"] == 9.0 and result["against"] == 0 and result["closed"] is False


def test_a_small_gap_with_too_many_significant_pairings_is_not_closed():
    rules = load()
    arm = {0: smap(range(7, 100))}                      # 93: base_only 7, arm_only 0, p = 0.016 in all 3
    result = rules.gap_closed(GRU, arm)
    assert result["gap"] == 7.0 and result["against"] == 3 and result["closed"] is False


def test_at_most_k_pairings_against():
    rules = load()
    arm = {0: smap(range(7, 107))}
    base_one = {0: smap(range(107)), 1: smap(range(7, 107)), 2: smap(range(7, 107))}
    base_two = {0: smap(range(107)), 1: smap(range(107)), 2: smap(range(7, 107))}
    one, two = rules.gap_closed(base_one, arm), rules.gap_closed(base_two, arm)
    assert one["against"] == 1 and one["closed"] is True and one["gap"] == pytest.approx(7 / 3)
    assert two["against"] == 2 and two["closed"] is False and two["gap"] == pytest.approx(14 / 3)


def test_k_scales_with_the_arm_seeds():
    rules = load()
    arm = {6: smap(range(7, 100)), 7: smap(range(100)), 8: smap(range(100))}
    result = rules.gap_closed(GRU, arm)
    assert (result["k"], result["pairings"], result["against"], result["closed"]) == (3, 9, 3, True)
    worse = {6: smap(range(7, 100)), 7: smap(range(7, 100)), 8: smap(range(100))}
    result = rules.gap_closed(GRU, worse)
    assert (result["against"], result["closed"]) == (6, False)


def test_t0_needs_a_gap_of_16():
    rules = load()
    assert rules.t0(GRU, {0: smap(range(84))})["holds"] is True
    assert rules.t0(GRU, {0: smap(range(85))})["holds"] is False
    assert rules.t0(GRU, {0: smap(range(84)), 1: smap(range(85))})["holds"] is False


def test_t1_margin_is_exact():
    rules = load()
    singles = {0: smap(range(60)), 1: smap(range(60)), 2: smap(range(100))}      # mean 220/3
    assert rules.t1(smap(range(90)), singles)["holds"] is True                    # 90 >= 89.33
    assert rules.t1(smap(range(89)), singles)["holds"] is False                   # 89 < 89.33
    whole = {0: smap(range(60)), 1: smap(range(60)), 2: smap(range(99))}         # mean 73
    assert rules.t1(smap(range(89)), whole)["holds"] is True                      # 89 >= 89 exactly


def test_t1_needs_wins_for_e_a_against_s0_and_s1_only():
    rules = load()
    no_s1 = {0: smap(range(50)), 1: smap(range(100)), 2: smap(range(10))}        # vs s1: 5 to 0, p = 0.0625
    result = rules.t1(smap(range(105)), no_s1)
    assert result["holds"] is False and result["pairs"][0]["win"] is True and result["pairs"][1]["win"] is False
    no_s2 = {0: smap(range(50)), 1: smap(range(50)), 2: smap(range(105))}        # s2 tied: not required
    assert rules.t1(smap(range(105)), no_s2)["holds"] is True
    against = {0: smap(range(150)), 1: smap([]), 2: smap([])}                    # significant, but for s0
    assert rules.t1(smap(range(100)), against)["holds"] is False


def test_t2_needs_e_a_and_e_c_each_closed():
    rules = load()
    closed, behind = smap(range(12, 104)), smap(range(90))
    assert rules.t2(GRU, closed, closed)["holds"] is True
    assert rules.t2(GRU, closed, behind)["holds"] is False
    assert rules.t2(GRU, behind, closed)["holds"] is False


def test_t3_ensemble_range_at_most_half_the_null_range():
    rules = load()
    means = {"E-a": Fraction(70), "E-b": Fraction(110), "E-c": Fraction(90)}
    assert rules.t3({"E-a": 100, "E-b": 110, "E-c": 120}, means)["holds"] is True     # 20 <= 40 / 2
    assert rules.t3({"E-a": 100, "E-b": 110, "E-c": 121}, means)["holds"] is False    # 21 > 20
    thirds = {"E-a": Fraction(211, 3), "E-b": Fraction(110), "E-c": Fraction(90)}     # null range 119/3
    assert rules.t3({"E-a": 100, "E-b": 110, "E-c": 120}, thirds)["holds"] is False   # 20 > 119/6
    with pytest.raises(ValueError):
        rules.t3({"E-a": 100, "E-b": 110}, means)


def test_spearman_uses_average_ranks():
    rules = load()
    assert rules.spearman([1, 2, 3, 4, 5, 6], [2, 1, 3, 4, 5, 6]) == pytest.approx(1 - 6 * 2 / 210)
    assert rules.spearman([1, 2, 3, 4, 5, 6], [3, 1, 2, 4, 5, 6]) == pytest.approx(1 - 6 * 6 / 210)
    assert rules.spearman([1, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]) == pytest.approx(0.9856107606091623, abs=1e-12)
    assert rules.spearman([6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 6]) == pytest.approx(-1)
    with pytest.raises(ValueError):
        rules.spearman([1, 2, 3], [1, 2])


def test_screen_selection_breaks_ties_by_collisions_then_seed():
    rules = load()
    by_collisions = {6: (50, 10), 7: (50, 8), 8: (60, 0), 9: (60, 20), 10: (30, 0), 11: (20, 0)}
    assert rules.s_select(by_collisions) == ([7, 8, 9], [6, 10, 11])
    by_seed = {6: (50, 5), 7: (40, 3), 8: (40, 3), 9: (60, 1), 10: (10, 0), 11: (20, 0)}
    assert rules.s_select(by_seed) == ([6, 7, 9], [8, 10, 11])


def test_s0_needs_a_screen_span_of_10():
    rules = load()
    assert rules.s0({6: 40, 7: 50, 8: 45, 9: 41, 10: 42, 11: 43})["holds"] is True     # span 10
    assert rules.s0({6: 41, 7: 50, 8: 45, 9: 41, 10: 42, 11: 43})["holds"] is False    # span 9


def test_t4_threshold_and_not_testable():
    rules = load()
    screen = {6: 1, 7: 2, 8: 3, 9: 4, 10: 5, 11: 6}
    assert rules.t4(screen, {6: 2, 7: 1, 8: 3, 9: 4, 10: 5, 11: 6}, s0_holds=True)["holds"] is True
    edge = rules.t4(screen, {6: 3, 7: 1, 8: 2, 9: 4, 10: 5, 11: 6}, s0_holds=True)
    assert edge["holds"] is True and edge["rho"] == pytest.approx(29 / 35)            # exactly the critical value
    tied = {6: 1, 7: 1, 8: 1, 9: 2, 10: 2, 11: 3}
    low = rules.t4(tied, {6: 1, 7: 1, 8: 1, 9: 3, 10: 3, 11: 2}, s0_holds=True)
    assert low["holds"] is False and low["rho"] == pytest.approx(0.8)                  # tied ranks, 0.8 < 29/35
    skipped = rules.t4(screen, {6: 2, 7: 1, 8: 3, 9: 4, 10: 5, 11: 6}, s0_holds=False)
    assert skipped["holds"] is None and skipped["rho"] == pytest.approx(1 - 12 / 210)
    with pytest.raises(ValueError):
        rules.t4(screen, {6: 1, 7: 2}, s0_holds=True)


def test_t5_needs_s_sel_closed_and_16_above_s_rest():
    rules = load()
    sel = {6: smap(range(100)), 7: smap(range(100)), 8: smap(range(100))}
    rest = {9: smap(range(84)), 10: smap(range(84)), 11: smap(range(84))}
    assert rules.t5(GRU, sel, rest)["holds"] is True                                    # 100 >= 84 + 16
    near = {9: smap(range(84)), 10: smap(range(84)), 11: smap(range(85))}
    assert rules.t5(GRU, sel, near)["holds"] is False                                   # 100 < 84.33 + 16
    behind = {6: smap(range(90)), 7: smap(range(90)), 8: smap(range(90))}
    low = {9: smap(range(10)), 10: smap(range(10)), 11: smap(range(10))}
    assert rules.t5(GRU, behind, low)["holds"] is False                                 # gap 10: not closed


def test_compound_is_three_valued():
    rules = load()
    assert rules.compound(t0=True, gate=True, parts=[True, True]) == "true"
    assert rules.compound(t0=True, gate=True, parts=[True, False]) == "false"
    assert rules.compound(t0=False, gate=True, parts=[True, True]) == "not testable"
    assert rules.compound(t0=True, gate=False, parts=[True, True]) == "not testable"
    with pytest.raises(ValueError):
        rules.compound(t0=True, gate=True, parts=[True, None])


def test_exact_boundaries_where_floats_disagree():
    rules = load()
    singles = {0: smap(range(48)), 1: smap(range(50)), 2: smap(range(34))}       # mean 44, but 48/3 + 50/3 + 34/3 == 44.00000000000001
    assert rules.t1(smap(range(60)), singles)["holds"] is True                    # 60 >= 44 + 16 exactly
    sel = {6: smap(range(26)), 7: smap(range(26)), 8: smap(range(27))}          # 79/3
    rest = {9: smap(range(10)), 10: smap(range(10)), 11: smap(range(11))}        # 31/3: 79/3 >= 31/3 + 16 exactly
    base = {0: sel[6], 1: sel[7], 2: sel[8]}                                     # gap 0, nothing significant
    assert rules.t5(base, sel, rest)["holds"] is True                             # in floats 79/3 < 31/3 + 16, either summation


def test_differing_layout_sets_are_refused():
    rules = load()
    shifted = {layout + 1: ok for layout, ok in smap(range(90)).items()}
    with pytest.raises(ValueError):
        rules.gap_closed(GRU, {0: shifted})
    with pytest.raises(ValueError):
        rules.t1(shifted, {0: smap(range(60)), 1: smap(range(60)), 2: smap(range(60))})
```

Red line expected: `FileNotFoundError`/missing module for `scripts/phase10_rules.py` (19 tests fail).
Fixtures checked while folding rev 2 against a scratch reference implementation (outside the repo): 19 pass.

### Delegation block (to Qwen)

File: `scripts/phase10_rules.py` only (new). The Interfaces block verbatim (module docstring, imports and
every signature/docstring), plus: count successes as `sum(m.values())`; never convert a mean to float before
a comparison; average ranks: sort indices by value, give each run of equal values the mean of its 1-based
positions, as `Fraction`s; all sums in `Fraction`; `math.sqrt` only inside `spearman`; no numpy/scipy; do not edit `phase08_rules.py`, `nav_compare.py` or `tests/`.

### Acceptance

- 19 tests pass; full suite = T2 + 19.
- **M1 fixtures on real flights (Claude, before T5):** `_scripts/p10/m1_fixtures.py` (Windows `python`,
  run from the repo; reads `runs/phase08/gru-B-seed{0,1,2}/episodes.csv` and
  `runs/phase08/tf-small-seed{0..5}-B/episodes.csv`, success map `{int(layout_id): success in ("True", "1")}`)
  prints `gap_closed` for known-bad (GRU s0–2 vs `tf-small` s0–5) and known-good (vs s3–5) and exits 0 iff
  known-bad `closed` is False and known-good `closed` is True. Expected (pre-checked with
  `phase08_rules.cross_pairings` while drafting this plan): known-bad gap 26.333, against 9 of 18 (k = 6) →
  not closed; known-good gap −0.333, against 1 of 9 (k = 3) → closed. Guard known-bad: `--swap` (expects
  the opposite outcomes) exits 1. If the known-good does **not** score closed, stop: the rule is revised
  in the spec with the user before T5 (spec §4). Output copied to
  `docs/phases/10-tf-gap/artifacts/m1-fixtures.txt`.

### Known-bads (Claude, `/tmp/p10-t3`)

(1) `gap_successes` returns arm − base (sign flipped) with the sign assert removed; (2) `gap < 8`; (3) `against < k`;
(4) k = number of pairings; (5) t1 margin `>` instead of `>=`; (6) t1 requires a win against s2 too;
(7) t1 win without direction (`p < 0.05` only); (8) t3 `<`; (9) ordinal ranks in `spearman`; (10)
`s_select` prefers more collisions; (11) `s_select` prefers the higher seed; (12) `s0` `> 10`; (13) `t4`
ignores `s0_holds`; (14) `compound` returns "false" when the gate fails; (15) t5 compares float means
(`sum / 3`); (16) float means as `a/3 + b/3 + c/3` (killed by the t1 boundary: 48/3 + 50/3 + 34/3 =
44.00000000000001); (17) float means as `sum(counts) / 3` or `sum(c / 3 for c in counts)` (killed by the t5
boundary 79/3 vs 31/3 + 16). Each must fail a test. Checked while folding rev 2 on the scratch reference:
(16) and both forms of (17) fail `test_exact_boundaries_where_floats_disagree`. Note: for t1 the
`sum(counts) / 3` form is equivalent at every reachable boundary (an integer count equals mean + 16 only
when the sum divides by 3, where the float is exact); recorded, not a gap.

## T4 — span 1400000–1400149 (Claude)

1. **Red test** `tests/test_phase10_ranges.py` = phase 09's with `(1400000, 1400149)` and name
   `"phase 10 tf-gap courses"`; red `KeyError: (1400000, 1400149)` recorded.
2. **Span smoke:** `_scripts/p10/span_smoke.py` (p09's with 1400000–1400150) prints `150/150 generate with a
   route`; known-bad (`layout + 1`) fails.
3. **Registration** `_scripts/p10/register_ranges.py` (p09's pattern; CRLF; each anchor once):
   `planned-ranges.json` appends the row after the 1390000 row; `seed-ranges.md` adds
   `| 1400000–1400149 | val | challenge | phase 10 tf-gap courses |` after the 1390000 row and the sentence
   "1400000–1400149 (val, challenge) are the phase 10 courses: flown in arm B by the GRU, `tf-small` seeds
   0–11 and the E-a, E-b, E-c and G-E ensembles, never logged to `data/`." after the phase 09 one.
   `check_ranges.py data --retired data/flights` exit 0; CRLF holds; suite = T3 + 1. Commit `Register phase 10 courses`.

## T5 — predictions Part 19 (Claude)

`_scripts/p10/add_part19.py` appends `## Part 19 — transformer–GRU gap (committed <date>, before seeds 6–11
train or any screen or evidence flight)`: a set-up paragraph (span, command `--layout-offset 400000
--episodes 150`, every checkpoint path and ensemble membership from Conventions, screen span 1370000–1370074
`--layout-offset 370000 --episodes 75`, gates E0/S0, E1 threshold 52, the T9 drop rule verbatim from this
plan (only G-E drops automatically; anything else unstarted → stop and ask), the E0 result from T2 and the
rule that a T6 E0 rerun (real E-a config differs from the smoke one) replaces it, spec SHA `2e9b854`, rules SHA = T3's code commit) then spec §4 **verbatim**
(checked as a byte substring of the spec). Asserts the last `## Part` is 18 and "Part 19" is absent;
keeps CRLF. Commit `Register predictions for phase 10`; full SHA → **`PRED`** row; written into
`_scripts/p10/pred.inc` (as p09's, `P10_*` hook), `screen.py`, `score10.py`. Acceptance:
`git diff PRED~1 PRED --stat` lists only `predictions.md`; fake-`PRED` known-bad: `P10_KGB=1
P10_FAKE_PRED=<parentless sha> bash -c 'source pred.inc'` exits 6.

## T6 — train seeds 6–11, calibrate, ensemble configs (Claude)

1. `_scripts/p10/train10.sh` (detached; sources `pred.inc` first — known-bad: fake `PRED` → exit 6, no
   output dir created): for s in 6..11 in parallel, `bash $S8/train_tf.sh $s $R10/world/tf-small/seed$s`
   (recipe unchanged), then `OMP_NUM_THREADS=1 $PY -m dreamnav calibrate --world $O/world.pt --data $VAL4
   --output $O/world-cal.pt > $O/calibrate.log`; prints `seed s rc secs` per step. Refuses any `$O` that
   exists.
2. Recipe check: `$S8/check_recipe.py` on each new `training.json` against seed 3's
   (`$R8W/tf-small/seed3/training.json`): every argument equal except `seed`/`output`; known-bad: seed 3 vs
   a `training.json` copy with `patience` 9 fails.
3. `_scripts/p10/ens10.sh`: `calibrate --ensemble` for E-a, E-b, E-c (`tf-small` members) and G-E (GRU
   members) on `$VAL4`, to `$R10/ens/<name>/ensemble.json`; each: exit 0, `members` = the Conventions
   paths in order, `0 < risk_threshold < 1`. E-a's json: `members` and `risk_threshold` equal
   `~/p10-smoke/t1/ens-a.json`'s (else rerun E0 on it with `e0.sh`; the rerun replaces T2's E0, as
   pre-registered in Part 19; recorded).
4. **Live smoke (spec smoke 4, in this task):** `_scripts/p10/t6_smoke.sh` flies seed 6 single
   (`evaluate` as T1's smoke with `--world $R10/world/tf-small/seed6/world-cal.pt`, no ensemble config) to
   `~/p10-smoke/t6/seed6`: exit 0, 5 rows on 1950000–1950004, `summary.json` `checkpoint_sha256` of that file.
5. Row records: per seed `best_val_loss`, epochs, rc, secs; four thresholds. Artifacts: the four
   `ensemble.json` and six `training.json` copied to `docs/phases/10-tf-gap/artifacts/`. Commit
   `Phase 10 T6 seeds and ensembles` (artifacts + row).

## T7 — flight scripts and smokes (Claude)

`_scripts/p10/fly.sh NAME` = p09's with `pred.inc`; `OFFSET=400000`, `OUT=$R10/$NAME`, logs `~/p10-logs`;
`CKPT` may hold several paths; `EXTRA` appended to the evaluate line. Names (anything else → exit 8):
- `gru-B-seed[012]`: `$L5/seed$s/world-cal.pt`.
- `tf-small-seed<s>-B`, s ∈ 0..11 (regex `^tf-small-seed([0-9]|1[01])-B$`): path by seed from Conventions.
- `ens-a-B`, `ens-b-B`, `ens-c-B`, `gru-ens-B`: `CKPT` = the three member paths of E-a / E-b / E-c / G-E,
  `EXTRA="--ensemble-config $R10/ens/<E-a|E-b|E-c|G-E>/ensemble.json"`.
- Screen: `tf-small-seed<s>-SCR`, s ∈ 6..11, and `ens-a-E1`: as the `-B` / `ens-a-B` name but
  `OFFSET=370000; EPISODES=75; OUT=$R10/screen/$NAME`.
Latency gate (exit 9, from `runs/phase06/bench.json`): kept for single `tf-small` and GRU names as p09;
**skipped for ensemble names** (E0 labels, never refuses — Q1). Refusals as p09: output exists 3, a
checkpoint or config missing 4, dirty `dreamnav`/`scripts` 5, `PRED` 6. `DRY=1` prints
`<CKPT...> | CTRL OFFSET EPISODES OUT EXTRA`.

`_scripts/p10/check_flight.py <dir> <first> <n> <controller> <ckpt>... [--ensemble-config J]` = p09's minus
`--cw`, plus: `checkpoint_sha256` has exactly one entry per checkpoint, each matching; `mpc_config
["collision_weight"]` is None; `mpc_planner["members"]` = the given paths in order;
`mpc_planner["disagreement_weight"]` == 0; with `--ensemble-config`, `mpc_planner["risk_threshold"]` == the
json's. Known-good: T1's `~/p10-smoke/t1/ens-a-flight` with the three paths and the smoke json passes;
known-bads: the same with members reordered fails; with a two-path list fails; T6's seed-6 smoke checked
against seed 7's path fails.

`route_check.sh`: `DRY=1` for every name in `t8_names.txt` and `t9_names.txt` against a literal expected
table (paths, offset, episodes, config); exits 8 for `tf-small-seed12-B`, `ens-d-B`, `tf-small-seed5-SCR`,
`gru-B-seed3`. `fly_batch.sh <names.txt>` = p09's (four at a time, `skip.txt`).

`SMOKE=1` sets `OFFSET=950000; EPISODES=5; OUT=~/p10-smoke/fly/$NAME`.
Smokes (`SMOKE=1`, 1950000–1950004, to `~/p10-smoke/fly/<NAME>`): `ens-a-B` (**spec smoke 3**: rc 0,
`check_flight` with `--ensemble-config` OK, `mpc_planner.members` the three paths), `tf-small-seed6-B`
(**spec smoke 4** through `fly.sh`), `gru-ens-B`, `tf-small-seed0-B`, `gru-B-seed0`. Refusal known-bads:
existing output → 3, dirty `scripts/` → 5, fake `PRED` → 6. Scripts copied to
`docs/phases/10-tf-gap/artifacts/`.

## T8 — screen and early read E1 (Claude)

1. `fly_batch.sh t8_names.txt`: `ens-a-E1` first (≈ 20 min), then `tf-small-seed6..11-SCR`, four at a time.
   All pass `check_flight.py <dir> 1370000 75 mpc+subgoal <ckpt...>` (with `--ensemble-config` for E1).
2. `_scripts/p10/screen.py` (refuses without `PRED`, exit 6): per seed successes and collisions
   (collision = `collision` column true), `phase10_rules.s0`, `phase10_rules.s_select`; E1 = `ens-a-E1`
   successes ≥ 52, with the reference checked: mean successes of `runs/phase07/tf-small-seed{0,1,2}-B`
   (`layout_seed_start` 1370000, 75 rows each) must equal 133/3 = 44.333 (else stop and record). Writes
   `$R10/screen/screen.json` = `{"screen": {...}, "s0": {...}, "s_sel": [...], "s_rest": [...], "e1": {...}}`
   and the artifact copy. Known-good: the real dirs; known-bads: one dir missing → exit nonzero; the
   phase 07 reference read from seed 1 twice → the check stops.
3. Commit `Freeze phase 10 screen selection` (screen.json artifact + row). S-sel/S-rest, S0 and E1 are
   never revised after this commit.

## T9 — fresh flights (Claude)

`t9_names.txt`, in this order (longest first; the droppable tail last, per the drop rule):
`ens-a-B`, `ens-c-B`, `ens-b-B`, `gru-B-seed0`, `gru-B-seed1`, `gru-B-seed2`, `tf-small-seed0-B` …
`tf-small-seed8-B`, `tf-small-seed9-B`, `tf-small-seed10-B`, `tf-small-seed11-B`, `gru-ens-B` (19).
At the deadline only `gru-ens-B` may be dropped automatically; any other unstarted name → stop and ask the
user. Launch time and deadline into the row. Check (`t9_check.sh`, as p09's): every flight
passes `check_flight.py <dir> 1400000 150 mpc+subgoal <ckpt...>` (with `--ensemble-config` for the four
ensembles); all `episodes.csv` share one sorted layout list; summary rates match episode counts; known-good
= T8's dirs (fail = 0); known-bads: a smoke dir (other layouts) → rc 1, a flipped success → rate mismatch rc 1.
S/C/T and fallback columns recorded per flight.

## T10 — score, results, gates (Claude)

1. `_scripts/p10/score10.py` (modelled on `score9.py`; refuses without `PRED`, exit 6 — **spec smoke 6**,
   nothing written): success maps as `score8.success_map`; T0 `t0(gru, tf-small s0–5)`; T1
   `t1(ens-a, {s0, s1, s2})`; T2 `t2(gru, ens-a, ens-c)` ("not testable" if T0 fails); T3
   `t3({E-a, E-b, E-c}, {s0–2, s3–5, s6–8 member means as Fractions})`; T4 `t4(screen, fresh s6–11, S0)`;
   T5 `t5(gru, S-sel, S-rest)` ("not testable" if T0 or S0 fails, or — only by the user's answer at the
   deadline — a seed 9–11 was not flown); T6
   descriptive: `cross_pairings(gru, {0: G-E})` and `gap_closed(gru, {0: E-b})`, arm E vs G-E gap,
   s6–11 vs s0–5 successes, per-flight collisions/timeouts/`fallbacks_risk`/`fallbacks_no_valid`/
   `fallbacks_non_finite`; compounds via `compound`. Every E result carries E0's label. `--selftest`: per T
   one known-good and one known-bad fixture (reusing T3's maps); mutants (T2 on E-b instead of E-c, T3
   margin ½ → 1, T5 without the S-rest margin) killed.
2. `results.md`, `artifacts/score.json`, Part 19 outcomes appended (CRLF kept).
3. Gates: full suite green (count recorded); **spec smoke 5**: `golden_fly.sh $G10/gru-B-final` equals
   `$G/gru-B` and `golden_tfs.sh $G10/tfs-final` equals `$G10/tfs-head-a`; `git diff 4cda808 -- dreamnav/`
   empty (or only T1's recorded defect fix); `ast_same.py 4cda808 scripts/bench_planner.py KEYS
   observation_at bench` exit 0; port-guard clean for this project; status clean except `?? .claude/`.

## Time

T0 ≈ 45 min; T1 ≈ 45 min (+ 1 h on a defect); T2 ≈ 1 h (Qwen + review + E0); T3 ≈ 1.5 h; T4–T5 ≈ 40 min;
T6 ≈ 30 min (training ≈ 15 min); T7 ≈ 45 min; T8 ≈ 30 min (E1 ≈ 20 min alongside singles); T9 ≈ 2.5 h;
T10 ≈ 1 h. Total ≈ 10 h.

## Review fold (rev 2)

Adversarial plan review of rev 1 (`d235611`), folded as follows:

| Finding | Fold |
|---|---|
| B1 T1 fixture | `delta.weight` std .3 → .02; `history()` ranges uniform 1–4 m. Re-run at HEAD while folding: 3 passed; mutants 1/2/4/5 killed, 3 killed only by `test_ensemble.py::test_a_candidate_must_be_valid_under_every_member` (T1 known-bads). Fallback widened to fixture-only edits (inputs/weights/seeds), recorded; a fixture failure never routes `planner.py` to Qwen. |
| B2 parking safety | `qwen_run.sh` always via `run_in_background`; `trap restore EXIT INT TERM`; each `mv` asserts source gone and destination present; standalone `unpark.sh`; `header.inc` guard exit 7 if `p10-parked/{data,runs}` exists or `data/`/`runs/` missing; continuation note line `parked: yes/no` (Conventions); T0 validates the trap (TERM a fake delegate mid-run) and `unpark.sh` (good + bad). |
| M1 T4 threshold | `rho >= Fraction(29, 35)` decided exactly (`spearman_parts`); 29/35 (0.8286) pinned as a pass, a tied-rank 0.8 as a fail. Spec §4 text (0.83) unchanged; correction noted in spec §10, pending the user's confirmation at plan approval. |
| M2 float boundaries | `test_exact_boundaries_where_floats_disagree`: t1 (48, 50, 34 → 60) and t5 (79/3 vs 31/3 + 16). Run against float mutants on a scratch reference (outside the repo): all killed; t1's `sum/3` form is provably equivalent (T3 known-bads 16–17). |
| M3 drop order | G-E is the only automatic deadline drop; seeds 9–11 (and anything else) unstarted → stop and ask (Order, T5, T9, T10). |
| m1 E0 rerun | Part 19 pre-registers that a T6 E0 rerun replaces the smoke E0 (T2, T5, T6). |
| m2 smokes | Smoke scripts skip-and-verify when output exists (Conventions). |
| m3 smoke dir | `~/p10-smoke` everywhere (E0 output, `fly.sh SMOKE=1`). |
| m4 bench members | `bench_ensemble` requires `--world` paths == `config["members"]` (order included); new test (T2 now 7 tests); known-bad 6b. |
| m5 layout sets | `test_differing_layout_sets_are_refused` (gap_closed, t1). T3 now 19 tests. |
| m6 | No change. |

## Deviations / takeovers

- T2 step 0: `qwen_run.sh` kills the delegate's whole process group (`set -m`; Git Bash has no `setsid`) and any running `qwen-bon*` container on restore (T0 found that grandchildren outlive a plain kill). Re-validated (T2 row).
- T2 red: `test_main_refuses_an_ensemble_config_with_one_world` also passes red-side (argparse exits 2 on the unknown flag).
