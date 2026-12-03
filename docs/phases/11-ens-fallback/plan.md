# Phase 11 — ensemble "no valid candidate" locks: task plan (rev 3)

Spec: `spec.md` rev 2 (`3895c50`) plus its "Decisions 2026-12-02" section (Q4 tiered quorum; Q5 the
fallback comparator is always flown — rev 3: best-by-mean-score; F6 read; 18 flights) and its "Plan-review clarifications"
(plan rev 2). Branch `yikai-ens-fallback` from local main `26e10d8`. Nothing is pushed; `origin` is never
touched. **Rev 2 (adversarial review folded, see "Adversarial review (rev 2)" at the end): user-approved
2026-12-02. Rev 3 (user decision 2026-12-02): T3's comparator is best-by-mean-score, not the warm-start
burst (see "Rev 3" at the end).** State lives in the status table; update it in the same commit that closes a task.

## Status

| Task | What | Owner | Status |
|---|---|---|---|
| T0 | Baseline suite count, `_scripts/p11` set-up, `qwen_run.sh` re-validated, goldens + E-a smoke reference at HEAD | Claude | **done** 2026-12-02 at `5ffc265` (rev 3): suite **707 passed**; `p11-parked` empty; sentinel sha256 (E-a ensemble.json) `2420c548df8dbd330f8e2a5bb149df9d5430940bef5f13cee8f28e6df7bc6f89`; `qwen_run.sh` good→0 (restored, sentinel same), bad.sh→5 (names README.md; restored byte-exact), bad_runs.sh→5 (quarantined, removed), WSL `dreamnav` probe→3 (nothing moved), TERM after parking→143 (restored); `unpark.sh` none→0, runs parked→0 (restored), parked+present→4; members E-a/E-c/G-E equal, swapped E-a→1; goldens `gru-B-head`=`$G10/gru-B-final`, `tfs-head`=`$G10/tfs-final`, flips fail on `success`; E-a ref `~/p11-smoke/ref/ens-a` = `~/p10-smoke/fly/ens-a-B` (episodes 5 rows, steps.csv 985 rows), `fallbacks_no_valid` 0,0,2,243,0; `prefix_check.py` self→0 (first_zero_step none,none,25,144,none), change before first zero→1, at first zero→0 |
| T1 | Tiered validity quorum (`valid_quorum`), `quorum_rescues`; smokes 1–3 + goldens — **riskiest** | tests/smokes Claude, code Qwen | **done** 2026-12-02. Red `96a6a56`: 8 failed (7× missing kw `valid_quorum`/`quorum`, CLI `unrecognized arguments: --valid-quorum`). Qwen attempt 1 via `qwen_run.sh` → exit 0, `p11-parked` empty, sentinel `2420c548…` unchanged; diff = 4 files, identical to the block's patch, LF kept. **Adversarial review:** no blocker/major; rulings (Rev 3a): blank line above `class CEMPlanner` restored (Claude, +1 line); tier risk = all-member mean kept (spec §3.2); **known minor:** under the tier `last_predictions` = member 0's even if member 0 rejected (visualization only). `ast_same.py` extended to `Class.method` (`79db1b2`; known-good 0; known-bads `CEMPlanner._rollout`, `CEMPlanner.reset`, `MPCConfig` → 1): `CEMPlanner._member_rollout CEMPlanner.observe_transition` 0, `EnvConfig config_dict save_json` 0. Tests 8/8; suite **715** = 707 + 8. Mutants (`t1_mutants.sh`, scratch `/tmp/p11-t1`): M1, M4, M5, M5b, M6, M14 killed; M2, M3 survive (equivalent, as planned). Smoke 1 (q3) pass: `quorum_rescues` all 0, 5 eps / 985 steps equal to the reference. Smoke 2 (q2): rc 0, summary K=2 + members = `$EA`; per-episode `prefix_check` failed (ep 3 differs at row 0: generator seeded per flight) → `prefix_check.py` made **flight-level** (Rev 3a), validated in `t1_prefix.sh` (self 0; q2 0: eps 0–1 equal, ep 2 equal to step 25, eps 3–4 not compared; earlier-episode change 1; before-zero-row change 1; at row 0; later episode 0); q2 per ep (all S; no_valid/rescues) 0/0, 0/0, 1/1, 0/1, 1/2. Smoke 3 pass (one world K=1 → 2 + `valid_quorum`; K=4 → 2). Goldens: `gru-B-t1` = `gru-B-head` (471), `tfs-t1` = `tfs-head` (598), and re-flown after the review fix (`t1_final.sh`) equal again. Checkers `t1_smoke_check.py` (ref → 1, q2 `--zero` → 1, q3 → 0), `t1_summary_check.py` (K=3 → 1, swapped → 1, good → 0). |
| T2 | D0 per-member validity stats (`--validity-stats`, `validity.csv`); smoke 4 | tests/smokes Claude, code Qwen | **done** 2026-12-02. Red `99e2c24`. Red: 7 failed (ImportError `validity_columns` ×3; IndexError ×2 and empty `validity_rows` ×1 — tests set `validity_rows = []`, nothing appends; CLI `unrecognized arguments: --validity-stats`). Block patch rebased one context line onto the restored blank line (Deviations). Qwen attempt 1 via `qwen_run.sh` → exit 0, `p11-parked` empty, sentinel `2420c548…` unchanged; diff = cli/evaluate/planner (+80/−9), identical to the rebased patch, LF kept; config untouched. `ast_same.py 99e2c24 dreamnav/evaluate.py validate_config step_row ece reliability evaluate_world` 0. `test_ensemble.py` 39 passed; suite **722** = 715 + 7. **Smoke 4** (`t2_smoke.sh`, `~/p11-smoke/t2/stats`, 94 s): `compare_golden` vs reference 5 eps / 985 steps equal; `validity.csv` rows per episode 0, 0, 2, 243, 0 = `fallbacks_no_valid`; every row's step is an all-zero `raw_a` step; header = `episode,layout_id` + `validity_columns(3)`; checker known-bads (one row deleted; ep-3 row moved to step 0) → 1. First D0 look (not a gate): non-empty union (`n_any` ≥ 1) ep 2 2/2, **ep 3 243/243**; `m*_hover_fail_k` over ep 3's 729 member-steps: −1 (hover valid) 244, 1:2, 2:2, 3:27, 4:210, 5:2, 6:1, 7:194, 8:41, 9:6. Goldens re-flown to `/tmp/p11-t2s` equal `gru-B-head` / `tfs-head`. **Adversarial review:** no blocker/major; MINORs recorded, no code change: (1) a non-finite candidate is also counted under `goal_jump`/`speed`/`lidar_low`/`lidar_high` (per-term counts are not a partition; T8 step 4 note added); (2) under `mpc+rule` the row `step` (act calls) stops matching the env step (D0 flies `mpc+subgoal`, unaffected); (3) flag-on latency columns are not comparable to flag-off. Mutants (`t2_mutants.sh`, scratch `/tmp/p11-t2`) 13/13 killed: M7, M8, M9 goal .5/.7, speed 3.8/4.2, lidar_low −.15/−.35, lidar_high +.3/+.7, M9i, M13, M15. Suite 722 and goldens above were run on the committed code (unchanged after review). |
| T3 | Best-by-mean-score fallback comparator (`--fallback-action best-mean`, rev 3); smoke 8 | tests/smokes Claude, code Qwen | **done** 2026-12-02. Red `3ba9779`. Red: 9 × `TypeError: MPCConfig.__init__() got an unexpected keyword argument 'fallback_action'`. Qwen attempt 1 via `qwen_run.sh` → exit 0, `p11-parked` empty, sentinel `2420c548…` unchanged; diff = 4 files (+54/−11), identical to the block's patch (applied with 1-line offsets), LF kept. `test_ensemble.py` 48 passed; suite **731** = 722 + 9. `git diff 26e10d8 --stat -- dreamnav/` = cli, config, evaluate, planner. **No-flag identity** (`t3_smoke.sh` → `~/p11-smoke/t3/noflag`): 5 eps / 985 steps equal to the reference. **Smoke 8** (`~/p11-smoke/t3/fb`): rc 0; flight-level `prefix_check` 0 (eps 0–1 equal, ep 2 equal to step 25, eps 3–4 not compared); `fallback_action` = `best-mean`; per ep (picks / no_valid (ref) / risk (ref) / S): 0/0(0)/0(0)/S, 0/0(0)/0(0)/S, 1/0(2)/0(0)/S, 1/0(243)/0(0)/S (ref S), 0/0(0)/0(0)/S; the FB flight has no all-zero `raw_a` row at all (moved-after-first-zero n/a). Ep 3 is past the shared-generator shift, so its 243 → 0 is not a paired comparison. Checker known-bad (quorum flight) → 1. Smoke 1 re-flown at T3 code (`/tmp/p11-t3s/q3`) passes. Refusals: best-mean + quorum → 2, `warm-start` → 2. Goldens `gru-B-t3` = `gru-B-head`, `tfs-t3` = `tfs-head`. **Adversarial review:** no blocker/major; mechanism: a flown pick shifts the warm start from the picked sequence (not zeroed), breaking the hover fixed point, so single-pick recovery is plausible. MINORs (no code change; Part 20 / T8 step 4 / T11 F6 notes added): (1) a risk-vetoed pick counts only `risk_above_threshold` (hovered picks ≤ `fallbacks_risk` FB − AND), and with `--validity-stats` a pick step writes no validity row, so FB's `validity.csv` undercounts AND no-valid steps (never used as that count); (2) `best_mean` counts the returned action, not proof of movement under a veto controller — every phase 11 flight is `mpc+subgoal`. Mutants (`t3_mutants.sh`, scratch `/tmp/p11-t3`): B1–B9 killed, B10 survives (equivalent, as planned). Suite 731 and goldens above were run on the committed code (unchanged after review). |
| T4 | `scripts/phase11_rules.py` + spec §4 real-data fixtures (`t4_fixtures.py`, before Part 20) | tests Claude, code Qwen | **done** 2026-12-02 `9c776ae`. Red `b0420fe`. Qwen file byte-identical to t4_block.md (LF), parked dir empty, sentinel unchanged. Review: no blocker; fixes applied by Claude (Deviations): 150-row / one-outcome guards in `flight`, 150-layout guard in `paired`, f3 name-set guard, `n_any` "1" test row, f3 real-data fixtures; T11 block gets F3 None → "not testable" and F6 per-ensemble FB-vs-AND `paired`. 11/11 T4 tests, suite 742; `t4_fixtures.py` 19/19 ok, exit 0 (known-bad `and b > c` → 3 FAIL, exit 1; `c >= b` equivalent, p=1 at c==b); mutants (`/tmp/p11-t4`, tests or fixtures): plan's 12 + `n_any > 1` + 4 guard removals, 17/17 killed |
| T5 | Flight tooling: `fly.sh`, `check_flight.py`, `d0a_check.py`, `prefix_check.py`, `route_check.sh` (DRY only; its `SMOKE=1` flights run in T7 step 2) | Claude | **done** (T7 step 2 passed 2026-12-02). `fly.sh`, `pred.inc`, `ksel.py`, `check_flight.py`, `d0a_check.py`, `route_check.sh`, `prefix_runs.sh`, `fly_batch.sh`, `t5_guards.sh`. `route_check.sh`: 15 literal rows OK, 3 KSEL → exit 4 until `ksel.py` prints K (then AND row + `--valid-quorum K`), 8 unknown names → 8; altered row → 1. Review (1 MAJOR + minors, all applied): MAJOR `pred.inc` KGB bypass (`P11_FAKE_PRED=HEAD` passed) → a fake that is an ancestor of HEAD is refused; known-bads now a real parentless `commit-tree` commit and HEAD-as-fake (both → 6, the latter by the ancestor check); `check_flight.py` requires `valid_quorum` and `fallback_action` keys when first ∈ {1400000, 1410000} (phase 10 ens-a-B → 1 for that reason); `ksel.py` git mode requires KSEL ancestor of HEAD (nonexistent / parentless / HEAD-without-artifact → 4); new known-bads: missing ensemble.json / checkpoint → 4 (scratch copies), d0a column / row dropped → 2; `fly_batch.sh` logs the real routing rc; `prefix_runs.sh` label = REF zero-row count. Earlier row said 33 guards; it was 30. `t5_guards.sh` now 42/42 ok (39 exit-code checks + 3 reason checks); latency → 9 known-bad deferred to T7 (PRED=NONE refuses first) |
| T6 | Register span 1410000–1410149 (smoke 7) | Claude | **done** 2026-12-02 (this commit). Red `KeyError: (1410000, 1410149)`; `span_smoke.py` 150/150 generate with a route (known-bad `layout + 1` → AssertionError, rc 1); `register_ranges.py` ok (CRLF kept in both files); `check_ranges.py data --retired data/flights` exit 0; smoke 7 evaluate on offset 410000 rc 0 (layout 1410000); suite 743 (T4 + 1) |
| T7 | Predictions Part 20 → `PRED`; then T5's fly.sh smokes + refusal known-bads | Claude | **done** 2026-12-02. Part 20 committed `3cc2a0c` (`add_part20.py`: spec §4 + Decisions 2026-12-02 + C1 + drop rule verbatim, byte-substring asserted; last Part was 19; CRLF kept; diff lists only predictions.md, 157 lines). Step 2 (`t7_smokes.sh`, 0 failures): SMOKE=1 flights ens-a-AND / D0 / FB / K2 / gru-B-seed0 all `flight OK`; goldens ref vs AND and D0 985 rows equal on 23 columns; prefix_runs FB, K2 PREFIX OK; dirty `scripts/` → 5, no output. `t5_guards.sh` rerun with real PRED: 0 failures (fake PRED parentless / HEAD → 6; latency known-bad → 9, no output). Guards need an empty `~/p11-smoke/fly` (smoke outputs collide → exit 3); run with T7's outputs moved aside |
| T8 | Batch 1: D0 ×3 + FB ×2 (spent span); gates D0a, D0b; F4 | Claude | **done** 2026-12-03. `fly_batch.sh t8_names.txt` 23:45 → BATCH DONE 01:06 (deadline 01:55), 5/5 rc 0. Step 2: `check_flight` 5/5 OK. Step 3 **D0a pass** ×3 (`ens-a-D0`/`ens-a-B`, `ens-c-D0`/`ens-c-B`, `gru-ens-D0`/`gru-ens-B`). Step 4 `d0_read.py` (executor; reviewed: gates via `phase11_rules`; validated on T7 smoke: good 0, all-`n_any`=0 → `passes` false, fake PRED / HEAD → 6, nothing written): **D0b passes** E-a 4089/4109 = 0.995; **F4 holds** (E-a 0.995, G-E 3929/3950 = 0.995). `n_two` E-a 3322/4109, E-c 1213/3497, G-E 2329/3950; `n_any` E-c 1755/3497 = 0.50; lidar_low ≈ 95–100 % of rejections (incl. non-finite, overlapping terms); locks E-a 8, E-c 6, G-E 5 → `d0.json` artifact. Step 5 FB (never gates): `ens-a-FB` S/C/T 127/23/0 (AND 125/17/8), best_mean_picks 363, fallbacks_risk 1; `ens-c-FB` 130/19/1 (AND 123/20/7), picks 484, risk 14; `fallbacks_no_valid` 0 in both (no-valid steps fly a pick); AND-lock courses with ≥ 1 pick: E-a 5/8, E-c 6/6 (F6 not inert). `prefix_runs.sh` 2 pairs PREFIX OK rc 0 (2 episodes compared each, flight-level). **Fix:** `prefix_runs.sh` printed PREFIX OK on zero pairs (called with dirs) → now exit 2 "no pairs compared"; known-bad dir arg → 2, known-good pairs → 0. |
| T9 | K0 ×4 (spent span); freeze Ksel | Claude | **done** 2026-12-03. First launch 01:07 was session-tied and died at 88–98/150 when the paused session closed (evaluate.py writes nothing until the end; empty dirs moved to `runs/phase11/aborted/*-20261203-120446`). Relaunched 12:04 → BATCH DONE 12:36, 4/4 rc 0, `t8_check.sh` 4/4 flight OK. `k0_select.py` (real): 4 prefix pairs PREFIX OK (2 episodes each, flight-level); **Ksel = 1** (K1 S/C/T 259/41/0 vs K2 258/42/0, rule: more summed successes); no-valid steps K1 16, K2 161, AND 7606; early read Ksel timeouts 0 vs AND 15 (≤ 3 holds). Frozen 6fc1e27, pinned in `ksel.py` (df1e64d); `ksel.py` prints 1; `DRY=1 fly.sh ens-a-KSEL` → `--valid-quorum 1`, offset 410000. |
| T10 | Fresh flights ×9 (1410000–1410149) | Claude | done: single detached launch 13:24:53 (an earlier double launch was killed, empty dirs → `runs/phase11/aborted/*1324*`), BATCH DONE 14:22:12, 9/9 rc 0, none skipped. `t10_check.sh` → T10 CHECK fail=0 (layout lists identical, rates match); `t10_prefix.sh` → PREFIX OK (3 pairs, 1–2 episodes compared each). T: ens-a 2→0, ens-c 9→0, gru-ens 2→0. |
| T11 | `score11.py`, results, gates, smokes 5–6 | Claude | done 2026-12-03: score11 selftest 22/22, mutants killed; F0 F1 F3 F4 held, **F2 failed**, F6 inconclusive; compounds true / false / false. results.md, Part 20 outcomes appended (CRLF). Gates at 6fb62b1: suite 743; smoke 5 goldens equal $G10 (471 / 598 steps); no-flag E-a = ref (985); diff 4 files; ast_same rc 0 (planner as `CEMPlanner.observe_transition`; bare name reads missing since T1, known-bad `CEMPlanner.act` → 1); check_ranges 0; port-guard no line from this repo; smoke 6 PASS. |
| PRED | Part 20 commit SHA | `3cc2a0c7d49d945257b7ee94fc9282a354dd631d` | set in `pred.inc` |
| KSEL | K0-selected quorum (1 or 2) and the `Freeze phase 11 Ksel` commit SHA | — | — |
| RED | red-commit SHAs of T1, T2, T3, T4 (each written into its row when committed; every `<red commit>` below means this SHA) | — | T1 `96a6a56`, T2 `99e2c24`, T3 `3ba9779`, T4 `b0420fe` |

## Order and drop rule

Code first, riskiest first (T1 → T2 → T3 → T4), then tooling (T5), span (T6), predictions (T7), then flights
(T8 → T9 → T10) and scoring (T11). Every code task (T1–T3) carries its own live smoke and closes only when
its smoke passes; no flight starts before T7's `PRED` commit.

Flights (18): T8 = `ens-a-D0`, `ens-c-D0`, `gru-ens-D0`, `ens-a-FB`, `ens-c-FB` (5); T9 = `ens-a-K2`,
`ens-a-K1`, `ens-c-K2`, `ens-c-K1` (4); T10 = `gru-B-seed0..2`, `ens-a-AND`, `ens-c-AND`, `gru-ens-AND`,
`ens-a-KSEL`, `ens-c-KSEL`, `gru-ens-KSEL` (9).

Pre-committed drop order (nothing else is dropped without asking the user):
1. **D0b fails** (E-a non-empty fraction < ½, T8): T9 and T10 are dropped; the phase reports D0, F4 and FB
   vs AND (F6 "fb only"). Recorded, not asked.
2. **T10 deadline** = fresh launch + 2 h 45 min: only `gru-ens-AND` / `gru-ens-KSEL` may be dropped
   automatically, and **only as a pair** (rev 2): if either is unstarted at the deadline, the unstarted one is
   not launched and G-E leaves F0, F1 and F2 (sums and the per-ensemble clauses over E-a, E-c; F0's floor stays
   8); a finished G-E flight of the pair is reported descriptively (F5) only. Recorded. Any other unstarted
   name → stop and ask.
3. **T8 deadline** = launch + 2 h 10 min; **T9 deadline** = launch + 1 h 20 min. Nothing in T8/T9 is
   auto-droppable (FB is "always" by the user's decision): an unstarted name at the deadline → stop and ask.
4. Within code tasks nothing is droppable; T3 is not optional.

## Conventions (every task)

- **Scripts.** As phase 10 "Conventions" with `p11` for `p10`. Files in
  `C:\Users\Palomar\Desktop\RL&OC\Project\_scripts\p11\`, run as
  `MSYS_NO_PATHCONV=1 wsl -e bash -c "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/<name>.sh' <args>"`.
  Python goes in script files, never inline. Every shell script starts with `source
  "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"` = phase 10 `header.inc` (which sources
  the p08 header: `PY`, `L5`, `TF6`, `G`, `G8`, `S7`, …) plus:
  ```bash
  G10=~/dreamnav-golden/p10; G11=~/dreamnav-golden/p11; R10=runs/phase10; R11=runs/phase11
  S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11'; S10='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10'
  EA="$TF6/tf-small/seed0/world-cal.pt $TF6/tf-small/seed1/world-cal.pt $TF6/tf-small/seed2/world-cal.pt"
  EC="$R10/world/tf-small/seed6/world-cal.pt $R10/world/tf-small/seed7/world-cal.pt $R10/world/tf-small/seed8/world-cal.pt"
  GE="$L5/seed0/world-cal.pt $L5/seed1/world-cal.pt $L5/seed2/world-cal.pt"
  for d in data runs; do
    [ -e /mnt/c/Users/Palomar/p11-parked/$d ] && { echo "p11-parked/$d exists: run _scripts/p11/unpark.sh"; exit 7; }
    [ -d $d ] || { echo "$d/ missing from the repo: run _scripts/p11/unpark.sh"; exit 7; }
  done
  ```
  (`EA`/`EC`/`GE` must equal the `members` of `$R10/ens/{E-a,E-c,G-E}/ensemble.json` in order — T0 checks it.)
  Copies of every p11 script go to `docs/phases/11-ens-fallback/artifacts/scripts/` in the task's commit.
- **Tests are Claude's; code is Qwen's.** Claude appends the literal tests below to `tests/test_ensemble.py`
  (T1–T3) or creates `tests/test_phase11_rules.py` (T4), runs them, records the red line (missing keyword /
  attribute / module — not a fixture error), and commits red (`Add failing <x> tests`). Qwen writes the
  code (`Add <x>`). Claude never weakens an assertion to pass a diff. One-line commit messages, no trailers.
  Line endings: `dreamnav/*.py` are `eol=lf`; keep LF.
- **Delegation.** Only through `bash _scripts/p11/qwen_run.sh <block.md>` (Git Bash, Bash tool
  `run_in_background`) = phase 10's with `PARK="C:/Users/Palomar/p11-parked"`, `p11` paths, and sentinel
  sha256 of `runs/phase10/ens/E-a/ensemble.json` (recorded in T0). Whole-dir parking of `data/` and `runs/`
  by same-volume rename, `trap restore EXIT INT TERM`, refusal exit 3 if any WSL `dreamnav` process runs,
  exit 5 if the delegate touched anything outside its block's files. `_scripts/p11/unpark.sh` restores by
  hand; `header.inc` exits 7 while anything is parked. The continuation note carries `parked: yes/no`.
  No delegation while any flight runs (T1–T4 all precede T8). The delegate gets: the block, the Interfaces,
  the literal diff, the red tests; no torch in the sandbox, so no `verify:` lines. After every delegation
  `git status --porcelain` lists only the block's files plus `?? .claude/`.
- **Review the diff, not the self-report.** Claude compares the delegate's diff against the literal diff in
  the block (`git diff` vs the block's patch: identical up to whitespace, or every difference justified);
  then a **separate** adversarial-review agent attacks it; then Claude runs the task's mutants in a scratch
  copy `/tmp/p11-<task>` (never the shared tree). Every non-equivalent mutant must be killed; a survivor
  gets a test before the task closes. A wrong diff is re-delegated once with a tighter block; a second
  failure is taken over by Claude and recorded under Deviations.
- **Byte-identity** for goldens and smokes = `$S7/compare_golden.py REF NEW` (episodes.csv + steps.csv;
  latency/deadline columns dropped). **Prefix identity** = `_scripts/p11/prefix_check.py REF NEW` (T5;
  T1–T3 smokes use the T0 version as made **flight-level** in rev 3a: see "Rev 3a").
- **`PRED` is hard-coded** in every p11 script that flies or scores (`pred.inc`, sourced by `fly.sh`;
  repeated in `score11.py`, `d0_read.py`). Known-bad: `P11_KGB=1 P11_FAKE_PRED=<sha>` → exit 6.
- **Spans.** Spent span 1400000–1400149 (`--layout-offset 400000`) only via `fly.sh` in T8/T9. Fresh span
  1410000–1410149 (`--layout-offset 410000`) only via `fly.sh` in T10. Smokes: 1950000–1950004
  (`--layout-offset 950000 --episodes 5`), as phase 10. No `--split test`.
- **Long runs** (T8–T10) are detached via `fly_batch.sh` launched with the Bash tool's `run_in_background`;
  batch log `~/p11-logs/batch.out`; per-flight logs `~/p11-logs/<name>.fly.out`. Launch time and deadline go
  into the status row at launch.
- **Smokes are skip-and-verify** (as phase 10): output present → skip the run, run the same checks.
  Smoke outputs in `~/p11-smoke/`, goldens in `$G11`, both outside the mount and never parked.
- **Cold resume.** Every task is resumable from this file + the status table: each step names its output
  and the check that proves it done; re-running a done step is skipped by its output check. Red-commit SHAs
  go in the `RED` row at the red commit (T1–T4 acceptance diffs against them); a delegation interrupted
  mid-run is recovered with `unpark.sh` first (`header.inc` exit 7 says so), then `git status --porcelain`
  decides: block files dirty → review that diff as the delegate's output; clean → re-delegate.
- **Guards** (`qwen_run.sh`, `fly.sh` refusals and routing, `check_flight.py`, `d0a_check.py`,
  `prefix_check.py`, `score11.py`) are validated on a known-good and a known-bad; both results go in the row.

## T0 — baseline and set-up (Claude)

1. `git status --short` = `?? .claude/`; HEAD = the plan-approval commit on `yikai-ens-fallback`.
   Full suite at HEAD: `$S10/pytest.sh` equivalent → count recorded (phase 10 ended at 707 passed).
2. `_scripts/p11/` = copies of p10's `header.inc` (edited as Conventions), `qwen_run.sh`, `unpark.sh`,
   `fake/`, `ast_same.py`, `fly_batch.sh` (p10 → p11 everywhere), plus `t0_goldens.sh`.
   `C:/Users/Palomar/p11-parked` created empty.
3. `qwen_run.sh` validation (all via `run_in_background`), as phase 10 T0: `fake/good.sh` → exit 0, both dirs
   back, sentinel unchanged; `fake/bad.sh` → exit 5 naming the touched file; `fake/bad_runs.sh` → exit 5,
   quarantine; WSL `dreamnav` probe running → exit 3, nothing moved; TERM after parking → restore, exit 143.
   `unpark.sh` known-good / known-bad (parked + present → exit 4).
4. `EA`/`EC`/`GE` vs the three `ensemble.json` `members` (a 6-line `members_check.py`): equal; known-bad:
   `EA` with seeds 1 and 0 swapped → exit 1.
5. Goldens at HEAD (`t0_goldens.sh`): `golden_fly.sh $G11/gru-B-head` equals `$G10/gru-B-final`;
   `golden_tfs.sh $G11/tfs-head` equals `$G10/tfs-final`; flip known-bad fails on `success`.
6. **E-a smoke reference at HEAD** (needed by T1–T3 smokes): the phase 10 `fly.sh` route for
   `SMOKE=1 ens-a-B` re-flown at HEAD to `~/p11-smoke/ref/ens-a` with `--step-log` exactly as phase 10
   (same command line, printed by `DRY=1`); `compare_golden.py ~/p10-smoke/fly/ens-a-B ~/p11-smoke/ref/ens-a`
   passes; per-episode `fallbacks_no_valid` = 0, 0, 2, 243, 0. If the p10 smoke has no `steps.csv`, the
   comparison is on `episodes.csv` only and that is recorded.
7. `prefix_check.py REF NEW` (needed by T1–T3 smokes; spec smoke 2; **superseded by the flight-level check of
   rev 3a** — episodes after the one holding the flight's first zero row are not compared): for each episode, the `steps.csv` rows of
   REF up to and including the first row whose `raw_a` columns are all zero are compared to NEW's
   rows of the same episode **excluding** that row (every column except timing); all equal → exit 0, and it
   prints per episode `first_zero_step` (or `none`). Known-good: REF vs itself; known-bad: a NEW copy
   with one `raw_a` value changed at a step before the first zero → exit 1; second known-bad: the change at
   the first-zero row itself → exit 0 (that row is excluded by design).
Row: suite count, guard results, golden results, sentinel sha. Commit `Phase 11 T0 baseline` (status row +
artifacts/scripts).

## T1 — tiered validity quorum (tests + smokes Claude, code Qwen) — riskiest

### Interfaces
```text
dreamnav/config.py  MPCConfig.valid_quorum: int | None = None
                    __post_init__: not None and (bool, non-int, or < 1) -> ValueError("valid_quorum must be None or an integer >= 1.")
dreamnav/planner.py CEMPlanner.__init__: valid_quorum set and members < 2 -> ValueError("valid_quorum needs two or more members ...")
                                          valid_quorum > members -> ValueError("valid_quorum {q} exceeds the {m} members.")
                                          valid_quorum set and disagreement_weight != 0 -> ValueError("valid_quorum cannot be combined ...")
                    CEMPlanner.reset: fallback_reasons gains "quorum_rescue": 0 only when valid_quorum is not None
                    CEMPlanner._rollout(observation, actions, quorum=None) -> (score, predictions[0], mean risk)
                        quorum None or >= members: unchanged AND path (bit-identical)
                        else valid = (#members accepting) >= quorum; score = torch.where-masked mean over accepting members
                    CEMPlanner._search(obs, quorum=None) -> (best_sequence, best_prediction, best_risk)   [extracted CEM loop]
                        calls self._rollout(obs, actions) with exactly two arguments when quorum is None (monkeypatch compat)
                    CEMPlanner.act: AND search; if nothing valid and quorum < members: one re-run _search(obs, quorum=quorum);
                        found -> fallback_reasons["quorum_rescue"] += 1 (no fallback counted); else unchanged hover fallback
dreamnav/evaluate.py Controller.__init__: mpc_planner["valid_quorum"] = K only when K is not None
                    run_episode: row["quorum_rescues"] appended last only when the planner has the key
                    evaluate: valid_quorum set and len(controllers) != 1 -> ValueError("valid_quorum needs exactly one controller")
dreamnav/cli.py     planner_args: --valid-quorum (int, default None) -> MPCConfig(valid_quorum=...)
```
Not touched: `EnvConfig`, `config_dict`, `_member_rollout` scoring/validity maths, `observe_transition`,
the risk check, `route_subgoals.py`, every other module. `mpc_config` in `summary.json` (asdict) gains
`valid_quorum` always (null by default).

### Tests (literal; Claude appends to `tests/test_ensemble.py` and commits red)
Expected red: `TypeError: MPCConfig.__init__() got an unexpected keyword argument 'valid_quorum'` (8 tests).
**Counter semantics (rev 2, A3):** `quorum_rescue` counts every step at which the tier *found* a candidate,
including one the risk check then hovers (that step also counts `risk_above_threshold`). Hence, per episode,
`quorum_rescues + fallbacks_no_valid` = the steps at which AND found nothing (an exact identity F5 uses), and
"rescued" ≠ "flown": F5 reports `fallbacks_risk` Ksel − AND beside the rescue rate as the bound on rescues
the risk check hovered. `test_tier_rescue_then_risk_hover_counts_both` pins this (a diff that increments
after the risk check fails it).
```python
# ---- phase 11 T1: tiered validity quorum (spec §3.2, §5 (i)-(iv), (vi), (vii)) ----

class Stub(torch.nn.Module):
    """Deterministic stand-in member (phase 11). Each step predicts the observation with goal x reduced by
    gain * action[:, 0] (a forward first action makes progress). Rows in `bad` ("all" = every row) also get goal x
    + jump and lidar - drop, then fill {index: value}, and goal x = +inf when inf is True. Constant collision logit."""

    def __init__(self, gain=0.3, bad=(), jump=0.0, drop=0.0, inf=False, logit=-5.0, fill=None):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.gain, self.bad, self.jump, self.drop, self.inf, self.logit = gain, bad, jump, drop, inf, logit
        self.fill = fill or {}

    def expand_hidden(self, hidden, n, steps):
        return None

    def step(self, observation, action, hidden=None):
        prediction = observation.clone()
        prediction[:, 41] = observation[:, 41] - self.gain * action[:, 0]
        n = observation.shape[0]
        rows = list(range(n)) if self.bad == "all" else [row for row in self.bad if row < n]
        if rows:
            prediction[rows, 41] += self.jump
            prediction[rows, :32] -= self.drop
            for index, value in self.fill.items():
                prediction[rows, index] = value
            if self.inf:
                prediction[rows, 41] = float("inf")
        return prediction, torch.full((n,), self.logit), hidden


def quorum_planner(models, quorum=None, **arguments):
    return CEMPlanner(models, EnvConfig(), MPCConfig(valid_quorum=quorum, **SMALL), seed=0, **arguments)


def steps(planner, count=50):
    actions = []
    for k in range(count):
        obs = observation(k % 20)
        action = planner.act(obs)
        actions.append(action.copy())
        planner.observe_transition(obs, action)
    return actions


def same_actions(first, second):
    return len(first) == len(second) and all(np.array_equal(x, y) for x, y in zip(first, second))


def test_quorum_equal_to_the_member_count_is_the_and_path():               # spec §5 (i)
    torch.set_num_threads(1)
    obs, actions = torch.as_tensor(observation(2)), candidates()
    planner = prepared([make_model(7), make_model(8), make_model(9)])
    reference, _, _ = planner._rollout(obs, actions)
    assert torch.isfinite(reference).sum() >= 4                      # fixture: candidates valid under all three
    assert torch.equal(planner._rollout(obs, actions, quorum=None)[0], reference)
    assert torch.equal(planner._rollout(obs, actions, quorum=3)[0], reference)
    members = lambda: [make_model(7), make_model(8), Stub(bad="all", jump=1.0)]   # member 2 rejects everything
    no_flag, full = quorum_planner(members()), quorum_planner(members(), quorum=3)
    assert same_actions(steps(no_flag), steps(full))
    assert torch.equal(no_flag.generator.get_state(), full.generator.get_state())   # no tier re-run, no extra draws
    assert no_flag.fallback_reasons["no_valid_candidate"] == full.fallback_reasons["no_valid_candidate"] == 50
    assert full.fallback_reasons["quorum_rescue"] == 0 and "quorum_rescue" not in no_flag.fallback_reasons


def test_quorum_tier_scores_by_the_members_that_accept():                 # spec §5 (ii), (iii)
    obs, actions = torch.as_tensor(observation(2)), candidates()
    pair = [Stub(gain=0.1), Stub(gain=0.5, bad=[3, 5], jump=1.0)]
    alone, _, _ = quorum_planner(Stub(gain=0.1))._rollout(obs, actions)
    two, _, _ = quorum_planner(pair, quorum=2)._rollout(obs, actions, quorum=2)
    one, _, _ = quorum_planner(pair, quorum=1)._rollout(obs, actions, quorum=1)
    assert torch.isneginf(two[3]) and torch.isneginf(two[5])
    assert torch.isfinite(one[3]) and torch.equal(one[3], alone[3]) and torch.equal(one[5], alone[5])
    assert torch.isfinite(two[0]) and not torch.equal(two[0], alone[0])
    both_bad = [Stub(gain=0.1, bad=[5], jump=1.0), Stub(gain=0.5, bad=[3, 5], jump=1.0)]
    for quorum in (1, 2):
        score, _, _ = quorum_planner(both_bad, quorum=quorum)._rollout(obs, actions, quorum=quorum)
        assert torch.isneginf(score[5]) and torch.isfinite(score[0])


def test_quorum_refusals():                                               # spec §5 (iv)
    three = [Stub(), Stub(), Stub()]
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="valid_quorum"):
            MPCConfig(valid_quorum=bad)
    with pytest.raises(ValueError, match="valid_quorum"):
        quorum_planner(three, quorum=4)
    with pytest.raises(ValueError, match="valid_quorum"):
        quorum_planner(Stub(), quorum=1)
    with pytest.raises(ValueError, match="valid_quorum"):
        quorum_planner(three, quorum=2, disagreement_weight=0.5)
    assert quorum_planner(three, quorum=3).config.valid_quorum == 3
    assert MPCConfig().valid_quorum is None


def test_quorum_masks_a_non_finite_member_score():                         # spec §5 (vi): known-bad for R1
    obs, actions = torch.as_tensor(observation(2)), candidates()
    inf_member = Stub(gain=0.2, bad=[5], inf=True)
    probe = quorum_planner(inf_member)
    with torch.inference_mode():
        raw, valid, _, _ = probe._member_rollout(inf_member, None, 1.0, 0.0, obs, actions, 16, 4)
    assert not torch.isfinite(raw[5]) and not valid[5] and valid[0]   # fixture: the rejected score is inf/NaN
    s0, _, _ = quorum_planner(Stub(gain=0.1))._rollout(obs, actions)
    s1, _, _ = quorum_planner(Stub(gain=0.2))._rollout(obs, actions)
    s2, _, _ = quorum_planner(Stub(gain=0.5))._rollout(obs, actions)
    members = [Stub(gain=0.1), Stub(gain=0.2, bad=[5], inf=True), Stub(gain=0.5)]
    score, _, _ = quorum_planner(members, quorum=2)._rollout(obs, actions, quorum=2)
    assert torch.isfinite(score[5])
    assert torch.allclose(score[5], (s0[5] + s2[5]) / 2, rtol=0, atol=1e-6)
    assert torch.allclose(score[0], (s0[0] + s1[0] + s2[0]) / 3, rtol=0, atol=1e-6)


def test_tier_runs_only_where_and_finds_nothing():                         # spec §5 (vii)
    torch.set_num_threads(1)
    pair = lambda: [Stub(gain=0.3), Stub(gain=0.1)]
    no_flag, tier = quorum_planner(pair()), quorum_planner(pair(), quorum=1)
    assert same_actions(steps(no_flag, 20), steps(tier, 20))
    assert torch.equal(no_flag.generator.get_state(), tier.generator.get_state())
    assert tier.fallbacks == 0 and tier.fallback_reasons == ZERO | {"quorum_rescue": 0}
    rescue = lambda: [Stub(gain=0.3), Stub(gain=0.1, bad="all", jump=1.0)]
    plain, rescued = quorum_planner(rescue()), quorum_planner(rescue(), quorum=1)
    assert not plain.act(observation(2)).any()
    assert plain.fallback_reasons == ZERO | {"no_valid_candidate": 1}
    action = rescued.act(observation(2))
    assert action[0] > 0
    assert rescued.fallbacks == 0 and rescued.fallback_reasons == ZERO | {"quorum_rescue": 1}
    assert rescued.last_predictions is not None
    assert not torch.equal(plain.generator.get_state(), rescued.generator.get_state())   # the tier drew a second set


def test_tier_rescue_then_risk_hover_counts_both():                        # rev 2 (A3): pins the counter semantics
    rescue = lambda: [Stub(gain=0.3, logit=5.0), Stub(gain=0.1, bad="all", jump=1.0, logit=5.0)]
    planner = quorum_planner(rescue(), quorum=1)
    assert not planner.act(observation(2)).any()
    assert planner.fallbacks == 1 and planner.last_predictions is None and not planner.mean.any()
    assert planner.fallback_reasons == ZERO | {"risk_above_threshold": 1, "quorum_rescue": 1}


def three(tmp_path):
    paths = [save(tmp_path / f"m{k}.pt", k, collision_a=1.0, collision_b=0.0, risk_threshold=0.5) for k in (1, 2, 3)]
    config = tmp_path / "ensemble.json"
    config.write_text(json.dumps({"members": [str(p) for p in paths], "risk_threshold": 0.5}))
    return paths, config


def fly_three(tmp_path, name, paths, config, controllers=("mpc+subgoal",), **mpc):
    return evaluate(EnvConfig(scenario="challenge", max_steps=40), tmp_path / name, list(controllers), world=paths,
                    mpc_config=MPCConfig(horizon=3, candidates=8, elites=2, iterations=1, **mpc), episodes=2,
                    split="train", layout_offset=900_010, ensemble_config=config)


def test_evaluate_reports_the_quorum(tmp_path):
    paths, config = three(tmp_path)
    plain = fly_three(tmp_path, "plain", paths, config)
    tier = fly_three(tmp_path, "tier", paths, config, valid_quorum=2)
    assert "valid_quorum" not in plain["mpc_planner"] and tier["mpc_planner"]["valid_quorum"] == 2
    assert plain["mpc_config"]["valid_quorum"] is None and tier["mpc_config"]["valid_quorum"] == 2
    plain_rows, tier_rows = csv_rows(tmp_path / "plain/episodes.csv"), csv_rows(tmp_path / "tier/episodes.csv")
    assert "quorum_rescues" not in plain_rows[0]
    assert list(tier_rows[0])[-1] == "quorum_rescues" and list(tier_rows[0])[:-1] == list(plain_rows[0])
    assert all(int(row["quorum_rescues"]) >= 0 for row in tier_rows)
    with pytest.raises(ValueError, match="one controller"):
        fly_three(tmp_path, "two", paths, config, controllers=("mpc+subgoal", "guided"), valid_quorum=2)
    with pytest.raises(ValueError, match="valid_quorum"):
        fly_three(tmp_path, "four", paths, config, valid_quorum=4)


def test_cli_quorum_flags(tmp_path):
    paths, config = three(tmp_path)
    base = [sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc+subgoal", "--scenario", "challenge", "--max-steps", "20",
            "--episodes", "1", "--split", "train", "--layout-offset", "900010", "--horizon", "3", "--candidates", "8",
            "--elites", "2", "--iterations", "1", "--ensemble-config", str(config)]
    done = subprocess.run(base + ["--world", *map(str, paths), "--valid-quorum", "2", "--output", str(tmp_path / "ok")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "ok/summary.json").read_text())["mpc_planner"]["valid_quorum"] == 2
    for extra in (["--valid-quorum", "4"], ["--valid-quorum", "0"]):
        done = subprocess.run(base + ["--world", *map(str, paths), *extra, "--output", str(tmp_path / "bad")],
                              capture_output=True, text=True)
        assert done.returncode == 2, (extra, done.stderr)
    one = subprocess.run(base[:-2] + ["--world", str(paths[0]), "--valid-quorum", "1", "--output", str(tmp_path / "one")],
                         capture_output=True, text=True)
    assert one.returncode == 2 and "valid_quorum" in one.stderr
```

### Delegation block (to Qwen): `_scripts/p11/t1_block.md`
Files: `dreamnav/config.py`, `dreamnav/planner.py`, `dreamnav/evaluate.py`, `dreamnav/cli.py` only. Apply
exactly this patch (paths relative to the repo; `a/` = HEAD after T1's red commit). Do not edit tests,
docs, or any other file. Do not reformat surrounding code.
```diff
--- a/dreamnav/cli.py
+++ b/dreamnav/cli.py
@@ -23,6 +23,7 @@
     parser.add_argument("--ensemble-config")
     parser.add_argument("--disagreement-weight", type=float, default=0.0)
     parser.add_argument("--collision-weight", type=float, default=None)
+    parser.add_argument("--valid-quorum", type=int, default=None)
 
 
 def main():
@@ -136,7 +137,7 @@
             config = EnvConfig(scenario=args.scenario, waypoints=args.waypoints, max_steps=args.max_steps)
         if hasattr(args, "horizon"):
             mpc = MPCConfig(horizon=args.horizon, candidates=args.candidates, elites=args.elites, iterations=args.iterations,
-                            collision_weight=args.collision_weight)
+                            collision_weight=args.collision_weight, valid_quorum=args.valid_quorum)
         if args.command == "collect":
             from .data import collect
             result = collect(args.data, config, args.split, args.transitions, args.seed, pilots=args.pilots, eval_only=args.eval_only)
--- a/dreamnav/config.py
+++ b/dreamnav/config.py
@@ -64,12 +64,16 @@
     min_std: float = 0.08
     risk_threshold: float = 0.85
     collision_weight: float | None = None  # None -> the EnvConfig's collision_weight
+    valid_quorum: int | None = None  # phase 11: None -> AND only; K -> AND, then K-of-members where AND finds nothing
 
     def __post_init__(self):
         if self.horizon < 1 or self.iterations < 1 or not 2 <= self.elites <= self.candidates:
             raise ValueError("MPC needs positive horizon/iterations and 2 <= elites <= candidates.")
         if self.collision_weight is not None and not self.collision_weight >= 0:
             raise ValueError("collision_weight must be None or >= 0.")
+        if self.valid_quorum is not None and (isinstance(self.valid_quorum, bool) or not isinstance(self.valid_quorum, int)
+                                              or self.valid_quorum < 1):
+            raise ValueError("valid_quorum must be None or an integer >= 1.")
 
 
 def save_json(path, value):
--- a/dreamnav/evaluate.py
+++ b/dreamnav/evaluate.py
@@ -105,6 +105,8 @@
             self.mpc_planner = {"members": paths, "calibration": [list(pair) for pair in calibrations],
                                 "risk_threshold": self.planner.risk_threshold, "uncalibrated": bool(uncalibrated),
                                 "disagreement_weight": float(disagreement_weight)}
+            if self.planner.config.valid_quorum is not None:
+                self.mpc_planner["valid_quorum"] = self.planner.config.valid_quorum
             self.training_transitions = metadata[0]["train_transitions"]
             if name == "mpc+rule":
                 if rule_lead is None or rule_clearance is None:
@@ -262,6 +264,8 @@
            "fallbacks_non_finite": controller.planner.fallback_reasons["non_finite_observation"] if controller.planner else 0,
            "training_transitions": controller.training_transitions,
            "rule_hovers": getattr(controller, "rule_hovers", 0), "vetoed_steps": getattr(controller, "vetoed_steps", 0)}
+    if controller.planner is not None and "quorum_rescue" in controller.planner.fallback_reasons:
+        row["quorum_rescues"] = controller.planner.fallback_reasons["quorum_rescue"]
     return row, np.asarray(env.trajectory)
 
 
@@ -320,6 +324,8 @@
         raise ValueError("log_transitions must be positive")
     if step_log and stop_table is None:
         raise ValueError("step_log needs stop_table")
+    if mpc_config is not None and len(controllers) != 1 and mpc_config.valid_quorum is not None:
+        raise ValueError("valid_quorum needs exactly one controller")
     torch.set_num_threads(1)
     output = Path(output)
     output.mkdir(parents=True, exist_ok=True)
--- a/dreamnav/planner.py
+++ b/dreamnav/planner.py
@@ -5,7 +5,6 @@
 from .config import MPCConfig
 from .model import collision_probability
 
-
 class CEMPlanner:
     def __init__(self, model, env_config, config=None, seed=0, calibration=None, risk_threshold=None,
                  disagreement_weight=0.0):
@@ -24,6 +23,14 @@
         self.config = config or MPCConfig()
         self.risk_threshold = self.config.risk_threshold if risk_threshold is None else risk_threshold
         self.disagreement_weight = disagreement_weight
+        quorum = self.config.valid_quorum
+        if quorum is not None:
+            if members < 2:
+                raise ValueError("valid_quorum needs two or more members (--world checkpoints).")
+            if quorum > members:
+                raise ValueError(f"valid_quorum {quorum} exceeds the {members} members.")
+            if disagreement_weight != 0:
+                raise ValueError("valid_quorum cannot be combined with a nonzero disagreement_weight.")
         self.device = next(self.model.parameters()).device
         self.generator = torch.Generator(device=self.device).manual_seed(seed)
         self.reset()
@@ -39,6 +46,8 @@
         self.last_predictions = None
         self.fallbacks = 0
         self.fallback_reasons = {"non_finite_observation": 0, "no_valid_candidate": 0, "risk_above_threshold": 0}
+        if self.config.valid_quorum is not None:
+            self.fallback_reasons["quorum_rescue"] = 0
 
     @torch.inference_mode()
     def observe_transition(self, observation, action, goal_changed=False):
@@ -90,7 +99,7 @@
         return score, valid, predictions, risks
 
     @torch.inference_mode()
-    def _rollout(self, observation, actions):
+    def _rollout(self, observation, actions, quorum=None):
         n, horizon, _ = actions.shape
         scores, valids, predictions, risks = [], [], [], []
         for model, hidden, (a, b) in zip(self.models, self.hiddens, self.calibration):
@@ -100,24 +109,26 @@
             valids.append(valid)
             predictions.append(torch.stack(member_predictions, 1))
             risks.append(torch.stack(member_risks, 1))
-        score = torch.stack(scores).mean(0)
-        if self.disagreement_weight != 0 and len(self.models) > 1:
-            ranges = [p[..., :32] for p in predictions]
-            score = score - self.disagreement_weight * torch.stack(ranges).std(0, unbiased=False).mean((1, 2))
-        valid = valids[0]
-        for member_valid in valids[1:]:
-            valid = valid & member_valid
+        if quorum is None or quorum >= len(self.models):
+            score = torch.stack(scores).mean(0)
+            if self.disagreement_weight != 0 and len(self.models) > 1:
+                ranges = [p[..., :32] for p in predictions]
+                score = score - self.disagreement_weight * torch.stack(ranges).std(0, unbiased=False).mean((1, 2))
+            valid = valids[0]
+            for member_valid in valids[1:]:
+                valid = valid & member_valid
+        else:
+            # Phase 11 tier: valid under at least `quorum` members; score = mean over the members that accept.
+            # torch.where, never score * valid: a rejected member's score can be +-inf or NaN.
+            stacked = torch.stack(valids)
+            count = stacked.sum(0)
+            valid = count >= quorum
+            masked = torch.where(stacked, torch.stack(scores), torch.zeros((), device=self.device))
+            score = masked.sum(0) / count.clamp_min(1)
         score[~valid] = -torch.inf
         return score, predictions[0], torch.stack(risks).mean(0)
 
-    @torch.inference_mode()
-    def act(self, observation):
-        if not np.isfinite(observation).all():
-            self.fallbacks += 1
-            self.fallback_reasons["non_finite_observation"] += 1
-            self.last_predictions = None
-            return np.zeros(4, dtype=np.float32)
-        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
+    def _search(self, obs, quorum=None):
         cfg = self.config
         mean = self.mean.clone()
         std = torch.full_like(mean, .6)
@@ -128,7 +139,10 @@
             actions = (mean + std * noise).clamp(-1, 1)
             actions[0] = mean.clamp(-1, 1)
             actions[1].zero_()  # Include a hover candidate.
-            scores, predictions, risks = self._rollout(obs, actions)
+            if quorum is None:
+                scores, predictions, risks = self._rollout(obs, actions)
+            else:
+                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum)
             valid_count = int(torch.isfinite(scores).sum())
             if valid_count == 0:
                 continue
@@ -142,6 +156,22 @@
                 best_sequence = actions[winner].clone()
                 best_prediction = predictions[elite_ids[:8]].clone()
                 best_risk = float(risks[winner, 0])
+        return best_sequence, best_prediction, best_risk
+
+    @torch.inference_mode()
+    def act(self, observation):
+        if not np.isfinite(observation).all():
+            self.fallbacks += 1
+            self.fallback_reasons["non_finite_observation"] += 1
+            self.last_predictions = None
+            return np.zeros(4, dtype=np.float32)
+        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
+        best_sequence, best_prediction, best_risk = self._search(obs)
+        quorum = self.config.valid_quorum
+        if best_sequence is None and quorum is not None and quorum < len(self.models):
+            best_sequence, best_prediction, best_risk = self._search(obs, quorum=quorum)
+            if best_sequence is not None:
+                self.fallback_reasons["quorum_rescue"] += 1
         if best_sequence is None:
             self.fallbacks += 1
             self.fallback_reasons["no_valid_candidate"] += 1
```

### Acceptance
- The 8 new tests pass; full suite = T0 count + 8, no other change.
- `git diff <red commit> --stat` lists exactly the 4 files; the diff equals the block's patch.
- `$S10/ast_same.py <red commit> dreamnav/planner.py _member_rollout observe_transition` exit 0 (T1 does
  not touch them); `dreamnav/config.py EnvConfig config_dict save_json` exit 0.
- **Smoke 1** (`_scripts/p11/t1_smoke.sh`, E-a members `$EA`, `--ensemble-config $R10/ens/E-a/ensemble.json`,
  the T0 reference command line + `--valid-quorum 3`, to `~/p11-smoke/t1/q3`): `compare_golden.py
  ~/p11-smoke/ref/ens-a ~/p11-smoke/t1/q3` passes (episodes.csv gains only the last column
  `quorum_rescues`, all 0 — `compare_golden` is run on the csv with that column dropped by `t1_smoke_check.py`).
- **Smoke 2** (`--valid-quorum 2`, to `~/p11-smoke/t1/q2`): rc 0; `summary.json` `mpc_planner.valid_quorum`
  = 2 and `members` = `$EA` in order; `prefix_check.py ~/p11-smoke/ref/ens-a ~/p11-smoke/t1/q2` exit 0 (flight-level, rev 3a);
  `quorum_rescues` present; recorded per episode (S/C/T, `fallbacks_no_valid`, `quorum_rescues`).
- **Smoke 3**: `--valid-quorum 1` with one `--world` → exit 2, stderr contains `valid_quorum`;
  `--valid-quorum 4` with `$EA` → exit 2.
- **Goldens** (spec smoke 5 at T1): `golden_fly.sh $G11/gru-B-t1` and `golden_tfs.sh $G11/tfs-t1` equal T0's.

### Mutants (Claude, `/tmp/p11-t1`, mutating a copy of `dreamnav/planner.py`; must be killed)
M1 `torch.where(...)` → `torch.stack(scores) * stacked` (R1 known-bad; killed by (vi));
M4 tier condition drops `quorum < len(self.models)` (killed by (i): generator state);
M5 `quorum_rescue` not incremented; M5b increment moved after the risk check (rev 2; killed by
`test_tier_rescue_then_risk_hover_counts_both`); M6 tier score = plain mean over all members;
M14 `_search` always passes `quorum=` (killed by `test_hover_rule_is_strictly_above_the_threshold`'s 2-arg
monkeypatch). Equivalent (recorded, not a gap): M2 drop `clamp_min(1)` (count 0 only where `valid` is
false, overwritten by `-inf`); M3 `_rollout` takes the quorum branch at K = members (same set, same mean;
(i) still holds bit-for-bit on the fixture). All verified in a scratch run while writing this plan.

## T2 — D0 per-member validity stats (tests + smoke Claude, code Qwen)

### Interfaces
```text
dreamnav/planner.py TERMS = ("nonfinite", "goal_jump", "speed", "lidar_low", "lidar_high")
                    validity_columns(members) -> ["step","n_any","n_two","n_all"] + per member m:
                        m{m}_valid, m{m}_<term> for TERMS, m{m}_hover_valid, m{m}_hover_fail_k
                    validity_row(step, stats) -> dict in validity_columns order (sums over the CEM iterations;
                        hover columns from iteration 0, where candidate 1 is the hover sequence)
                    CEMPlanner.validity_rows: None (off) | list (on; evaluate sets it to [])
                    CEMPlanner.act_calls: reset to 0 in reset(), += 1 at the top of act(); row "step" = act_calls - 1
                    _member_rollout(..., stats=None): with a dict, counts per term the candidates whose FIRST failing
                        step fails that term (same thresholds, computed in place — never copied from planner_regime)
                    _rollout(..., quorum=None, stats=None), _search(obs, quorum=None, stats=None)
                    act: stats only for the AND search; a row is appended only at a no-valid step (after the tier, if any)
dreamnav/evaluate.py evaluate(..., validity_stats=False): needs exactly one MPC controller (ValueError "validity_stats ...");
                    writes output/validity.csv = ["episode","layout_id"] + validity_columns(members) (header even if empty)
dreamnav/cli.py     evaluate --validity-stats
```
Semantics recorded for the D0 read: `n_any` / `n_two` / `n_all` = candidates (of 4 × 128 per step) valid
under ≥ 1 / ≥ 2 / all members, summed over iterations; a step "has a non-empty union" when `n_any ≥ 1`.

### Tests (literal; appended after T1's; red = `ImportError: cannot import name 'validity_columns'` / `AttributeError`)
```python
# ---- phase 11 T2: validity statistics, stage D0 (spec §3.3, §5 (v)) ----

def test_validity_stats_change_nothing_and_count_by_hand():                # spec §5 (v)
    from dreamnav.planner import validity_columns
    torch.set_num_threads(1)
    members = lambda: [Stub(gain=0.3, bad=[0, 1], jump=1.0), Stub(gain=0.1, bad="all", drop=3.0)]
    plain, logged = quorum_planner(members()), quorum_planner(members())
    logged.validity_rows = []
    assert same_actions(steps(plain), steps(logged))
    assert torch.equal(plain.generator.get_state(), logged.generator.get_state())
    assert plain.validity_rows is None
    assert len(logged.validity_rows) == logged.fallback_reasons["no_valid_candidate"] == 50
    row = logged.validity_rows[3]
    assert list(row) == validity_columns(2)
    assert row == {"step": 3, "n_any": 28, "n_two": 0, "n_all": 0,
                   "m0_valid": 28, "m0_nonfinite": 0, "m0_goal_jump": 4, "m0_speed": 0, "m0_lidar_low": 0,
                   "m0_lidar_high": 0, "m0_hover_valid": 0, "m0_hover_fail_k": 0,
                   "m1_valid": 0, "m1_nonfinite": 0, "m1_goal_jump": 0, "m1_speed": 0, "m1_lidar_low": 32,
                   "m1_lidar_high": 0, "m1_hover_valid": 0, "m1_hover_fail_k": 0}


def test_validity_stats_count_each_candidate_at_its_first_failing_step():
    from dreamnav.planner import validity_columns
    planner = quorum_planner([Stub(gain=0.3, bad=[1], drop=1.0), Stub(gain=0.3, bad="all", jump=1.0)])
    planner.validity_rows = []
    assert not planner.act(observation(2)).any()
    row = planner.validity_rows[0]
    assert row["step"] == 0
    assert row["m0_hover_fail_k"] == 2 and row["m0_hover_valid"] == 0      # lidar 2 -> 1 -> 0 -> -1: fails at k = 2
    assert row["m0_lidar_low"] == 2 and row["m0_valid"] == 30              # once per iteration, not again at k = 3
    assert row["m1_goal_jump"] == 32 and row["m1_hover_fail_k"] == 0
    assert row["n_any"] == 30 and row["n_two"] == 0 and row["n_all"] == 0
    assert validity_columns(1) == ["step", "n_any", "n_two", "n_all", "m0_valid", "m0_nonfinite", "m0_goal_jump",
                                   "m0_speed", "m0_lidar_low", "m0_lidar_high", "m0_hover_valid", "m0_hover_fail_k"]


def test_validity_stats_see_speed_lidar_high_and_non_finite_rejections():
    planner = quorum_planner([Stub(bad="all", fill={32: 5.0}), Stub(bad="all", inf=True), Stub(bad="all", fill={0: 5.6})])
    planner.validity_rows = []
    planner.act(observation(2))
    row = planner.validity_rows[0]
    assert row["m0_speed"] == 32 and row["m0_goal_jump"] == 0 and row["m0_nonfinite"] == 0
    assert row["m1_nonfinite"] == 32
    assert row["m2_lidar_high"] == 32 and row["m2_lidar_low"] == 0


def test_validity_stats_use_the_planners_own_thresholds():
    inside = Stub(gain=0.0, bad="all", jump=0.55, drop=2.2, fill={32: 3.9, 0: 5.4}, logit=float("nan"))
    outside = Stub(gain=0.0, bad="all", jump=0.65, drop=2.3, fill={32: 4.1, 0: 5.6})
    planner = quorum_planner([inside, outside])
    planner.validity_rows = []
    planner.act(observation(2))
    row = planner.validity_rows[0]
    assert [row[f"m0_{term}"] for term in ("nonfinite", "goal_jump", "speed", "lidar_low", "lidar_high")] == [32, 0, 0, 0, 0]
    assert [row[f"m1_{term}"] for term in ("nonfinite", "goal_jump", "speed", "lidar_low", "lidar_high")] == [0, 32, 32, 32, 32]


def test_validity_stats_cover_the_and_search_only():
    members = lambda: [Stub(bad="all", jump=1.0), Stub(bad="all", drop=3.0)]
    plain, tiered = quorum_planner(members()), quorum_planner(members(), quorum=1)
    plain.validity_rows, tiered.validity_rows = [], []
    plain.act(observation(2))
    tiered.act(observation(2))
    assert len(plain.validity_rows) == 1 and tiered.validity_rows == plain.validity_rows


def test_evaluate_writes_validity_rows(tmp_path, monkeypatch):
    from dreamnav.planner import validity_columns
    original = CEMPlanner._member_rollout

    def strict(self, model, *args, **kwargs):                        # member 2 rejects every candidate
        score, valid, predictions, risks = original(self, model, *args, **kwargs)
        return score, valid & (model is not self.models[2]), predictions, risks
    monkeypatch.setattr(CEMPlanner, "_member_rollout", strict)
    paths, config = three(tmp_path)
    plain = fly_three(tmp_path, "plain", paths, config)
    logged = evaluate(EnvConfig(scenario="challenge", max_steps=40), tmp_path / "logged", ["mpc+subgoal"], world=paths,
                      mpc_config=MPCConfig(horizon=3, candidates=8, elites=2, iterations=1), episodes=2,
                      split="train", layout_offset=900_010, ensemble_config=config, validity_stats=True)
    timing = ("latency_mean_ms", "latency_p95_ms", "deadline_miss_fraction")
    untimed = lambda rows: [{k: v for k, v in row.items() if k not in timing} for row in rows]
    assert untimed(csv_rows(tmp_path / "plain/episodes.csv")) == untimed(csv_rows(tmp_path / "logged/episodes.csv"))
    assert np.array_equal(np.load(tmp_path / "plain/trajectories.npz")["mpc+subgoal_1"],
                          np.load(tmp_path / "logged/trajectories.npz")["mpc+subgoal_1"])
    assert not (tmp_path / "plain/validity.csv").exists()
    episodes = csv_rows(tmp_path / "logged/episodes.csv")
    with (tmp_path / "logged/validity.csv").open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["episode", "layout_id"] + validity_columns(3)
        rows = list(reader)
    assert sum(int(row["fallbacks_no_valid"]) for row in episodes) == len(rows) >= 1
    for episode, row in enumerate(episodes):
        mine = [v for v in rows if v["episode"] == str(episode)]
        assert len(mine) == int(row["fallbacks_no_valid"])
        assert all(v["layout_id"] == row["layout_id"] for v in mine)
        assert [int(v["step"]) for v in mine] == sorted({int(v["step"]) for v in mine})
        assert all(0 <= int(v["step"]) < 40 for v in mine)
    assert logged["mpc_planner"] == plain["mpc_planner"]
    with pytest.raises(ValueError, match="validity_stats"):
        evaluate(EnvConfig(scenario="challenge", max_steps=20), tmp_path / "guided", ["guided"], episodes=1, split="train",
                 layout_offset=900_010, validity_stats=True)
    with pytest.raises(ValueError, match="validity_stats"):
        evaluate(EnvConfig(scenario="challenge", max_steps=20), tmp_path / "pair", ["mpc+subgoal", "mpc"], world=paths,
                 mpc_config=MPCConfig(horizon=3, candidates=8, elites=2, iterations=1), episodes=1, split="train",
                 layout_offset=900_010, ensemble_config=config, validity_stats=True)


def test_cli_validity_stats_flag(tmp_path):
    paths, config = three(tmp_path)
    done = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc+subgoal", "--scenario", "challenge", "--max-steps",
                           "20", "--episodes", "1", "--split", "train", "--layout-offset", "900010", "--horizon", "3",
                           "--candidates", "8", "--elites", "2", "--iterations", "1", "--ensemble-config", str(config),
                           "--world", *map(str, paths), "--validity-stats", "--output", str(tmp_path / "cli")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "cli/validity.csv").read_text().startswith("episode,layout_id,step,n_any,n_two,n_all,m0_valid,")
```

### Delegation block (to Qwen): `_scripts/p11/t2_block.md`
Same four files, same rules; `a/` = HEAD after T2's red commit.
```diff
--- a/dreamnav/cli.py
+++ b/dreamnav/cli.py
@@ -97,6 +97,7 @@
     evaluation.add_argument("--stop-table", type=Path)
     evaluation.add_argument("--lead-threshold", type=float)
     evaluation.add_argument("--step-log", action="store_true")
+    evaluation.add_argument("--validity-stats", action="store_true")
     demo = sub.add_parser("demo", help="Run a visible flight or export an annotated video")
     environment_args(demo)
     planner_args(demo)
@@ -165,7 +166,8 @@
                               uncalibrated=args.uncalibrated, ensemble_config=args.ensemble_config,
                               disagreement_weight=args.disagreement_weight,
                               rule_lead=args.rule_lead, rule_clearance=args.rule_clearance,
-                              stop_table=args.stop_table, lead_threshold=args.lead_threshold, step_log=args.step_log)
+                              stop_table=args.stop_table, lead_threshold=args.lead_threshold, step_log=args.step_log,
+                              validity_stats=args.validity_stats)
         elif args.command == "demo":
             import pybullet as p
             from .env import DreamNavEnv
--- a/dreamnav/evaluate.py
+++ b/dreamnav/evaluate.py
@@ -313,7 +313,7 @@
 def evaluate(config, output, controllers, world=None, ppo=None, mpc_config=None, episodes=30, seed=0,
              split="test", layout_offset=0, log_episodes=None, log_transitions=None, allow_reserved=False,
              uncalibrated=False, ensemble_config=None, disagreement_weight=0.0, rule_lead=None, rule_clearance=None,
-             stop_table=None, lead_threshold=None, step_log=False):
+             stop_table=None, lead_threshold=None, step_log=False, validity_stats=False):
     if episodes < 1:
         raise ValueError("episodes must be positive")
     if log_episodes is not None and len(controllers) != 1:
@@ -324,6 +324,8 @@
         raise ValueError("log_transitions must be positive")
     if step_log and stop_table is None:
         raise ValueError("step_log needs stop_table")
+    if validity_stats and (len(controllers) != 1 or controllers[0] not in MPC_CONTROLLERS):
+        raise ValueError("validity_stats needs exactly one MPC controller")
     if mpc_config is not None and len(controllers) != 1 and mpc_config.valid_quorum is not None:
         raise ValueError("valid_quorum needs exactly one controller")
     torch.set_num_threads(1)
@@ -334,6 +336,7 @@
         log = EpisodeLog(log_episodes, split, config, controllers[0], seed, layout_offset, log_transitions)
     rows, paths, scene, mpc_planner, privileged, lead = [], {}, None, None, None, None
     step_rows = [] if step_log else None
+    validity, validity_members = ([] if validity_stats else None), 0
     complete = False
     try:
         env = DreamNavEnv(config)
@@ -350,6 +353,9 @@
                         controller = Controller(name, config, world, mpc_config, seed, **options)
                     mpc_planner = controller.mpc_planner
                     privileged = list(controller.privileged)
+                    if validity is not None:
+                        controller.planner.validity_rows = []
+                        validity_members = len(controller.planner.models)
                     if name == "mpc+lead-veto":
                         lead = {"threshold": float(lead_threshold), "lead_a": controller.lead_a, "lead_b": controller.lead_b}
                 else:
@@ -364,6 +370,10 @@
                                 raise ValueError(f"{error} Pass --allow-reserved (allow_reserved=True) to fly it on purpose.") from None
                         steps = {} if log is not None else None
                         row, path = run_episode(env, controller, layout_id, steps=steps, step_rows=step_rows, episode=episode)
+                        if validity is not None:
+                            validity += [{"episode": episode, "layout_id": layout_id} | item
+                                         for item in controller.planner.validity_rows]
+                            controller.planner.validity_rows.clear()
                         if log is not None:
                             log.add(env, steps, row)
                         rows.append(row)
@@ -392,6 +402,12 @@
             writer = csv.DictWriter(stream, fieldnames=STEP_COLUMNS)
             writer.writeheader()
             writer.writerows(step_rows)
+    if validity is not None:
+        from .planner import validity_columns
+        with (output / "validity.csv").open("w", newline="") as stream:
+            writer = csv.DictWriter(stream, fieldnames=["episode", "layout_id"] + validity_columns(validity_members))
+            writer.writeheader()
+            writer.writerows(validity)
     np.savez_compressed(output / "trajectories.npz", **paths)
     save_json(output / "first_course.json", scene)
     summaries = {}
--- a/dreamnav/planner.py
+++ b/dreamnav/planner.py
@@ -5,6 +5,30 @@
 from .config import MPCConfig
 from .model import collision_probability
 
+TERMS = ("nonfinite", "goal_jump", "speed", "lidar_low", "lidar_high")
+
+
+def validity_columns(members):
+    """Column names of one validity.csv row after "episode", "layout_id" (phase 11 stage D0)."""
+    columns = ["step", "n_any", "n_two", "n_all"]
+    for m in range(members):
+        columns += [f"m{m}_valid"] + [f"m{m}_{term}" for term in TERMS] + [f"m{m}_hover_valid", f"m{m}_hover_fail_k"]
+    return columns
+
+
+def validity_row(step, stats):
+    """One validity.csv row (without episode/layout_id) from the per-iteration dicts CEMPlanner._rollout appended."""
+    row = {"step": step, "n_any": sum(s["n_any"] for s in stats), "n_two": sum(s["n_two"] for s in stats),
+           "n_all": sum(s["n_all"] for s in stats)}
+    for m in range(len(stats[0]["members"])):
+        row[f"m{m}_valid"] = sum(s["member_valid"][m] for s in stats)
+        for term in TERMS:
+            row[f"m{m}_{term}"] = sum(s["members"][m][term] for s in stats)
+        row[f"m{m}_hover_valid"] = int(stats[0]["members"][m]["hover_fail_k"] < 0)
+        row[f"m{m}_hover_fail_k"] = stats[0]["members"][m]["hover_fail_k"]
+    return row
+
+
 class CEMPlanner:
     def __init__(self, model, env_config, config=None, seed=0, calibration=None, risk_threshold=None,
                  disagreement_weight=0.0):
@@ -31,6 +55,7 @@
                 raise ValueError(f"valid_quorum {quorum} exceeds the {members} members.")
             if disagreement_weight != 0:
                 raise ValueError("valid_quorum cannot be combined with a nonzero disagreement_weight.")
+        self.validity_rows = None
         self.device = next(self.model.parameters()).device
         self.generator = torch.Generator(device=self.device).manual_seed(seed)
         self.reset()
@@ -48,6 +73,7 @@
         self.fallback_reasons = {"non_finite_observation": 0, "no_valid_candidate": 0, "risk_above_threshold": 0}
         if self.config.valid_quorum is not None:
             self.fallback_reasons["quorum_rescue"] = 0
+        self.act_calls = 0
 
     @torch.inference_mode()
     def observe_transition(self, observation, action, goal_changed=False):
@@ -61,7 +87,7 @@
                 _, _, self.hiddens[i] = member.step(obs, act, self.hiddens[i])
         self.previous_action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
 
-    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon):
+    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon, stats=None):
         obs = observation[None].expand(n, -1)
         hidden = model.expand_hidden(hidden, n, horizon)
         score = torch.zeros(n, device=self.device)
@@ -71,6 +97,9 @@
         predictions, risks = [], []
         cfg = self.env_config
         collision_weight = cfg.collision_weight if self.config.collision_weight is None else self.config.collision_weight
+        if stats is not None:
+            stats.update({term: 0 for term in TERMS})
+            stats["hover_fail_k"] = -1
         for k in range(horizon):
             prediction, logits, hidden = model.step(obs, actions[:, k], hidden)
             risk = collision_probability(logits, a, b)
@@ -80,6 +109,18 @@
             plausible &= (prediction[:, 32:35].norm(dim=-1) < 4)
             plausible &= (prediction[:, :32].min(-1).values > -.25)
             plausible &= (prediction[:, :32].max(-1).values < cfg.lidar_range + .5)
+            if stats is not None:
+                # Phase 11 D0: attribute each candidate's first failing step to the terms that fail there.
+                newly = valid & ~(finite & plausible)
+                failing = {"nonfinite": ~finite,
+                           "goal_jump": ~((prediction[:, 41:44] - obs[:, 41:44]).norm(dim=-1) < .6),
+                           "speed": ~(prediction[:, 32:35].norm(dim=-1) < 4),
+                           "lidar_low": ~(prediction[:, :32].min(-1).values > -.25),
+                           "lidar_high": ~(prediction[:, :32].max(-1).values < cfg.lidar_range + .5)}
+                for term in TERMS:
+                    stats[term] += int((newly & failing[term]).sum())
+                if stats["hover_fail_k"] < 0 and bool(newly[1]):
+                    stats["hover_fail_k"] = k
             valid &= finite & plausible
             prediction = torch.nan_to_num(prediction)
             risk = torch.nan_to_num(risk, nan=1.)
@@ -99,16 +140,19 @@
         return score, valid, predictions, risks
 
     @torch.inference_mode()
-    def _rollout(self, observation, actions, quorum=None):
+    def _rollout(self, observation, actions, quorum=None, stats=None):
         n, horizon, _ = actions.shape
         scores, valids, predictions, risks = [], [], [], []
+        member_stats = []
         for model, hidden, (a, b) in zip(self.models, self.hiddens, self.calibration):
+            one = None if stats is None else {}
             score, valid, member_predictions, member_risks = self._member_rollout(
-                model, hidden, a, b, observation, actions, n, horizon)
+                model, hidden, a, b, observation, actions, n, horizon, stats=one)
             scores.append(score)
             valids.append(valid)
             predictions.append(torch.stack(member_predictions, 1))
             risks.append(torch.stack(member_risks, 1))
+            member_stats.append(one)
         if quorum is None or quorum >= len(self.models):
             score = torch.stack(scores).mean(0)
             if self.disagreement_weight != 0 and len(self.models) > 1:
@@ -126,9 +170,14 @@
             masked = torch.where(stacked, torch.stack(scores), torch.zeros((), device=self.device))
             score = masked.sum(0) / count.clamp_min(1)
         score[~valid] = -torch.inf
+        if stats is not None:
+            counts = torch.stack(valids).sum(0)
+            stats.append({"n_any": int((counts >= 1).sum()), "n_two": int((counts >= 2).sum()),
+                          "n_all": int((counts == len(valids)).sum()),
+                          "member_valid": [int(v.sum()) for v in valids], "members": member_stats})
         return score, predictions[0], torch.stack(risks).mean(0)
 
-    def _search(self, obs, quorum=None):
+    def _search(self, obs, quorum=None, stats=None):
         cfg = self.config
         mean = self.mean.clone()
         std = torch.full_like(mean, .6)
@@ -139,10 +188,10 @@
             actions = (mean + std * noise).clamp(-1, 1)
             actions[0] = mean.clamp(-1, 1)
             actions[1].zero_()  # Include a hover candidate.
-            if quorum is None:
+            if quorum is None and stats is None:
                 scores, predictions, risks = self._rollout(obs, actions)
             else:
-                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum)
+                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum, stats=stats)
             valid_count = int(torch.isfinite(scores).sum())
             if valid_count == 0:
                 continue
@@ -160,19 +209,23 @@
 
     @torch.inference_mode()
     def act(self, observation):
+        self.act_calls += 1
         if not np.isfinite(observation).all():
             self.fallbacks += 1
             self.fallback_reasons["non_finite_observation"] += 1
             self.last_predictions = None
             return np.zeros(4, dtype=np.float32)
         obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
-        best_sequence, best_prediction, best_risk = self._search(obs)
+        stats = None if self.validity_rows is None else []
+        best_sequence, best_prediction, best_risk = self._search(obs, stats=stats)
         quorum = self.config.valid_quorum
         if best_sequence is None and quorum is not None and quorum < len(self.models):
             best_sequence, best_prediction, best_risk = self._search(obs, quorum=quorum)
             if best_sequence is not None:
                 self.fallback_reasons["quorum_rescue"] += 1
         if best_sequence is None:
+            if stats is not None:
+                self.validity_rows.append(validity_row(self.act_calls - 1, stats))
             self.fallbacks += 1
             self.fallback_reasons["no_valid_candidate"] += 1
             self.last_predictions = None
```

### Acceptance
- 7 new tests pass; suite = T1 + 7. Diff equals the block's patch (`git diff <T2 red commit> -- dreamnav/`
  vs `t2_block.md`'s patch).
- `ast_same.py <red commit> dreamnav/evaluate.py validate_config step_row ece reliability evaluate_world` exit 0.
- **Smoke 4** (`_scripts/p11/t2_smoke.sh`: the T0 reference command + `--validity-stats` to
  `~/p11-smoke/t2/stats`): `compare_golden.py ~/p11-smoke/ref/ens-a ~/p11-smoke/t2/stats` passes;
  `validity.csv` rows per episode = `fallbacks_no_valid` (0, 0, 2, 243, 0); every row's `step` is a step
  whose `steps.csv` `raw_a` is all zero; header = `episode,layout_id` + `validity_columns(3)`; the
  episode-3 non-empty fraction and the k-distribution of `m*_hover_fail_k` recorded (first D0 look; not a
  gate). Checks in `t2_smoke_check.py`; known-bad: a copy of `validity.csv` with one row deleted → fail.

### Mutants (Claude, `/tmp/p11-t2`; all killed in the scratch run)
M7 `newly = ~(finite & plausible)` (counts later steps too); M8 hover index 0; M9 each threshold moved in
and out (goal .5/.7, speed 3.8/4.2, lidar_low −.15/−.35, lidar_high +.3/+.7); M9i `nonfinite` from the
prediction only; M13 `step` 1-based; M15 the tier re-run also logs stats (extra rows).

## T3 — best-by-mean-score fallback comparator (tests + smoke Claude, code Qwen) — rev 3

Rev 3 (user decision 2026-12-02, binding): the comparator changes from the rev 2 warm-start burst to
**best-by-mean-score** (spec Decisions, "Q5 rev 3"). Flag value `--fallback-action best-mean`.

**Semantics (literal).** At a step where the AND search found no valid candidate in any CEM round (and no
quorum is set: `best-mean` is refused with `valid_quorum`), the planner — instead of hovering — takes the
**pick**: the candidate with the highest plain member-mean score `torch.stack(scores).mean(0)`, plausibility
ignored, among candidates that are (1) finite under every member at every horizon step (the existing
`finite` term of `_member_rollout`: forecast and risk finite), (2) of finite mean score, and (3) whose first
action is not all zero. Masking is `torch.where(keep, plain, -inf)` — never a product — so NaN/inf never
ranks. No candidate kept → the unchanged hover no-valid fallback.
- **Pool = every CEM round of the AND search itself** (flights: 4 × 128 = 512 candidates; tests: 2 × 16).
  This matches T1: the tier's pool is also every round of a `_search` (best winner kept across all
  `iterations`). At a no-valid step the AND search never refits (every round hits `continue`), so its rounds
  are i.i.d. draws around the same `self.mean`, std 0.6 — the distribution of the tier's round 0. Recorded
  difference: the tier re-draws (extra generator draws, refits on quorum-valid elites); the comparator
  re-uses the AND draws and draws **no** extra noise, so a FB flight equals AND up to its first no-valid step.
- **Risk check = T1's.** The pick replaces `(best_sequence, best_prediction, best_risk)` exactly where a T1
  rescue does and goes through the same post-search code: member-mean step-0 risk strictly above
  `risk_threshold` → hover (`fallbacks` + 1, `risk_above_threshold` + 1, `mean` zeroed, `last_predictions`
  None); else flown like a normal step (`last_predictions` = member-0 forecasts of the top `min(elites, kept)`
  picks, `mean ← [seq[1:], seq[-1:]]`). A flown pick is **not** a fallback (no `fallbacks`, no
  `no_valid_candidate`; no validity row) — as a rescue.
- **Counter** `fallback_reasons["best_mean"]` (episodes.csv last column `best_mean_picks`) = steps that
  **flew** a pick (incremented after the risk check, so every counted step moved the drone: its first action
  is non-zero by (3)). This differs from T1's `quorum_rescue`, which counts before the risk check; per
  episode `best_mean_picks + fallbacks_no_valid + (picks the risk check hovered)` = AND-no-valid steps, the
  last term bounded by `fallbacks_risk` FB − AND.
- **Why (3).** The arm's point is "instead of hovering": candidate 1 is always the hover sequence and
  candidate 0 is all zero whenever the warm start is (cold start, after any hover); without (3) a pick could
  be the zero action and still count.
- `best-mean` with `disagreement_weight != 0` is refused (the pick uses the plain mean), as T1 refuses it.

### Interfaces
```text
dreamnav/config.py  MPCConfig.fallback_action: str = "hover"; __post_init__: not in ("hover","best-mean") -> ValueError;
                    "best-mean" with valid_quorum not None -> ValueError (both messages contain "fallback_action")
dreamnav/planner.py __init__: fallback_action "best-mean" and disagreement_weight != 0 -> ValueError("fallback_action ...")
                    reset: fallback_reasons gains "best_mean": 0 only when fallback_action == "best-mean"
                    _member_rollout(..., stats=None, finite_out=None): with a list, appends the (n,) bool "finite at
                        every step" mask (the existing `finite` term AND-ed over k); scores/validity unchanged
                    _rollout(..., quorum=None, stats=None, pick=None): with a list, appends one (n,) tensor =
                        torch.where(all-member finite & isfinite(plain mean) & first action non-zero, plain mean, -inf),
                        computed before `score[~valid] = -inf`; the returned (score, predictions[0], risk) unchanged
                    _search(obs, quorum=None, stats=None, pick=None): pick = None | dict; per round, the round's best
                        kept candidate replaces pick["score","sequence","prediction","risk"] when strictly better;
                        calls self._rollout(obs, actions) with exactly two arguments when quorum, stats, pick are None
                    act: pick = {} only when fallback_action == "best-mean"; after the tier block:
                        picked = best_sequence is None and bool(pick) -> best_* = pick's; then the unchanged code;
                        after `self.mean = ...` of a flown step: picked -> fallback_reasons["best_mean"] += 1
dreamnav/evaluate.py mpc_planner["fallback_action"] only when != "hover"; row["best_mean_picks"] last, only when set;
                    the one-controller check covers both flags ("valid_quorum and fallback_action need exactly one controller")
dreamnav/cli.py     planner_args --fallback-action (default "hover"; validated by MPCConfig, so a bad value exits 2)
```

### Tests (literal; appended after T2's; red = `unexpected keyword argument 'fallback_action'`)
Required properties and the test that pins each: (a) a NaN/inf member forecast can never be chosen —
`test_best_mean_pool_masks_every_non_finite_forecast` (inf goal → non-finite score; NaN lidar → *finite*
score, so a score-only mask fails), `test_best_mean_never_picks_a_non_finite_forecast` (a NaN goal forecast
that nan_to_num turns into a top score), `test_best_mean_pick_is_the_best_over_every_round` (no NaN in the
pool; pick = argmax over all rounds, with one fixture seed whose best is in round 0 and one in round 1);
(b) all non-finite → hover, counter 0 — `test_best_mean_hovers_when_no_candidate_is_finite`; (c) default
byte-identical — `test_default_fallback_is_byte_identical` (flag absent = explicit hover = best-mean on a
valid-everywhere fixture; absent = hover on a lock; the pick draws no extra noise); (d) red on the rev 2
warm-start semantics — `test_best_mean_flies_from_a_cold_lock` (warm-start hovered at a zero-mean step and
counted `no_valid_candidate`).
```python
# ---- phase 11 T3 (rev 3): best-by-mean-score fallback comparator (spec Decisions 2026-12-02, Q5 as changed) ----

class NanAhead(Stub):
    """Phase 11 T3 fixture: Stub, then goal x = NaN on every row whose action[:, 0] > 0.3. The planner's nan_to_num
    turns that into goal x = 0, a large *finite* progress score, so only the forecast-finiteness mask excludes it."""

    def step(self, observation, action, hidden=None):
        prediction, logits, hidden = super().step(observation, action, hidden)
        prediction[action[:, 0] > 0.3, 41] = float("nan")
        return prediction, logits, hidden


def best_planner(models, **arguments):
    return CEMPlanner(models, EnvConfig(), MPCConfig(fallback_action="best-mean", **SMALL), seed=0, **arguments)


def lock():
    return Stub(gain=0.1, bad="all", jump=1.0)          # finite forecasts; rejects every candidate (goal jump)


def test_best_mean_flies_from_a_cold_lock():                               # (d): red on the rev 2 warm-start semantics
    planner = best_planner([Stub(gain=0.3), lock()])
    action = planner.act(observation(2))                 # mean is all zero here: warm-start hovered at this step
    assert action[0] > 0
    assert planner.fallbacks == 0
    assert planner.fallback_reasons == ZERO | {"best_mean": 1}
    assert planner.last_predictions is not None and planner.mean.any()
    for k in range(3, 8):                                # a lock: every step flies a pick, none is a no-valid fallback
        assert planner.act(observation(k)).any()
    assert planner.fallbacks == 0 and planner.fallback_reasons == ZERO | {"best_mean": 6}


def test_best_mean_pool_masks_every_non_finite_forecast():                  # (a), pool level
    obs, actions = torch.as_tensor(observation(2)), candidates()
    members = [Stub(gain=0.1), Stub(gain=0.2, bad=[5], inf=True), Stub(gain=0.5, bad=[3], fill={0: float("nan")})]
    planner = best_planner(members)
    with torch.inference_mode():
        raw = [planner._member_rollout(m, None, 1.0, 0.0, obs, actions, 16, 4)[0] for m in members]
    assert not torch.isfinite(raw[1][5]) and torch.isfinite(raw[2][3])  # fixture: row 3's NaN forecast scores finite
    pool = []
    score, _, _ = planner._rollout(obs, actions, pick=pool)
    reference, _, _ = best_planner(members)._rollout(obs, actions)
    assert torch.equal(score, reference)                 # the pool changes nothing about the AND score
    assert len(pool) == 1 and pool[0].shape == (16,)
    assert torch.isneginf(pool[0][3]) and torch.isneginf(pool[0][5])
    assert not torch.isnan(pool[0]).any()
    rest = [k for k in range(16) if k not in (3, 5)]
    assert torch.allclose(pool[0][rest], torch.stack(raw).mean(0)[rest], rtol=0, atol=1e-6)


def test_best_mean_never_picks_a_non_finite_forecast():                     # (a), act level
    control = best_planner([Stub(gain=0.3), Stub(gain=0.3), lock()])
    assert control.act(observation(2))[0] > 0.3          # fixture: unmasked, the top candidate is strongly forward
    planner = best_planner([Stub(gain=0.3), NanAhead(gain=0.3), lock()])
    action = planner.act(observation(2))
    assert action.any() and action[0] <= 0.3
    assert (planner.mean[:, 0] <= 0.3).all()             # mean = the pick's steps 1.. : the whole pick is finite
    assert planner.fallbacks == 0 and planner.fallback_reasons == ZERO | {"best_mean": 1}


def test_best_mean_pick_is_the_best_over_every_round(monkeypatch):
    seen = []
    original = CEMPlanner._rollout

    def spy(self, observation, actions, **kwargs):
        result = original(self, observation, actions, **kwargs)
        seen.append((actions.clone(), kwargs["pick"][-1].clone()))
        return result
    monkeypatch.setattr(CEMPlanner, "_rollout", spy)
    rounds = set()
    for seed in (0, 1):
        seen.clear()
        planner = best_planner([Stub(gain=0.3), NanAhead(gain=0.3), lock()])
        planner.generator.manual_seed(seed)
        action = planner.act(observation(2))
        assert len(seen) == SMALL["iterations"]
        flat_actions = torch.cat([a for a, _ in seen])
        flat_scores = torch.cat([s for _, s in seen])
        assert not torch.isnan(flat_scores).any()
        best = int(flat_scores.argmax())
        rounds.add(best // SMALL["candidates"])
        assert np.array_equal(action, flat_actions[best, 0].numpy())
        assert torch.isneginf(flat_scores[1]) and torch.isneginf(flat_scores[0])   # hover and the zero warm start
    assert rounds == {0, 1}                              # fixture: seed 1's best is in round 0, seed 0's in round 1


def test_best_mean_hovers_when_no_candidate_is_finite():                    # (b)
    for broken in (Stub(gain=0.3, bad="all", inf=True), Stub(gain=0.3, bad="all", fill={0: float("nan")})):
        planner = best_planner([Stub(gain=0.3), broken])
        assert not planner.act(observation(2)).any()
        assert planner.fallbacks == 1 and planner.last_predictions is None and not planner.mean.any()
        assert planner.fallback_reasons == ZERO | {"no_valid_candidate": 1, "best_mean": 0}


def test_best_mean_keeps_the_risk_check():                                 # as the T1 rescue: risk hover, no count
    planner = best_planner([Stub(gain=0.3, logit=5.0), Stub(gain=0.1, bad="all", jump=1.0, logit=5.0)])
    assert not planner.act(observation(2)).any()
    assert planner.fallbacks == 1 and planner.last_predictions is None and not planner.mean.any()
    assert planner.fallback_reasons == ZERO | {"risk_above_threshold": 1, "best_mean": 0}


def test_default_fallback_is_byte_identical():                             # (c)
    torch.set_num_threads(1)
    hover_planner = lambda models: CEMPlanner(models, EnvConfig(), MPCConfig(fallback_action="hover", **SMALL), seed=0)
    pair = lambda: [Stub(gain=0.3), Stub(gain=0.1)]
    absent, explicit, best = quorum_planner(pair()), hover_planner(pair()), best_planner(pair())
    first = steps(absent, 20)
    assert same_actions(first, steps(explicit, 20)) and same_actions(first, steps(best, 20))
    assert torch.equal(absent.generator.get_state(), best.generator.get_state())
    assert absent.fallback_reasons == explicit.fallback_reasons == ZERO and best.fallback_reasons == ZERO | {"best_mean": 0}
    locked = lambda: [Stub(gain=0.3), lock()]
    absent, explicit, best = quorum_planner(locked()), hover_planner(locked()), best_planner(locked())
    assert same_actions(steps(absent, 10), steps(explicit, 10))
    assert absent.fallback_reasons == explicit.fallback_reasons == ZERO | {"no_valid_candidate": 10}
    best.act(observation(0))
    fresh = quorum_planner(locked())
    fresh.act(observation(0))
    assert torch.equal(fresh.generator.get_state(), best.generator.get_state())   # the pick draws no extra noise


def test_fallback_action_refusals():
    for bad in ("best", "Hover", "", "warm-start"):
        with pytest.raises(ValueError, match="fallback_action"):
            MPCConfig(fallback_action=bad)
    with pytest.raises(ValueError, match="fallback_action"):
        MPCConfig(fallback_action="best-mean", valid_quorum=1)
    with pytest.raises(ValueError, match="fallback_action"):
        best_planner([Stub(), Stub()], disagreement_weight=0.5)
    assert MPCConfig().fallback_action == "hover"
    assert best_planner([Stub()]).config.fallback_action == "best-mean"


def test_evaluate_reports_best_mean_picks(tmp_path):
    paths, config = three(tmp_path)
    plain = fly_three(tmp_path, "plain", paths, config)
    best = fly_three(tmp_path, "best", paths, config, fallback_action="best-mean")
    assert best["mpc_planner"]["fallback_action"] == "best-mean" and "fallback_action" not in plain["mpc_planner"]
    assert best["mpc_config"]["fallback_action"] == "best-mean" and plain["mpc_config"]["fallback_action"] == "hover"
    rows, plain_rows = csv_rows(tmp_path / "best/episodes.csv"), csv_rows(tmp_path / "plain/episodes.csv")
    assert list(rows[0])[-1] == "best_mean_picks" and list(rows[0])[:-1] == list(plain_rows[0])
    assert all(int(row["best_mean_picks"]) >= 0 for row in rows)
    with pytest.raises(ValueError, match="one controller"):
        fly_three(tmp_path, "two", paths, config, controllers=("mpc+subgoal", "guided"), fallback_action="best-mean")
    done = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc+subgoal", "--scenario", "challenge", "--max-steps",
                           "20", "--episodes", "1", "--split", "train", "--layout-offset", "900010", "--horizon", "3",
                           "--candidates", "8", "--elites", "2", "--iterations", "1", "--ensemble-config", str(config),
                           "--world", *map(str, paths), "--fallback-action", "best-mean", "--output", str(tmp_path / "cli")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "cli/summary.json").read_text())["mpc_planner"]["fallback_action"] == "best-mean"
    for extra in (["--fallback-action", "warm-start"], ["--valid-quorum", "2", "--fallback-action", "best-mean"]):
        done = subprocess.run([sys.executable, "-m", "dreamnav", "evaluate", "--controllers", "mpc+subgoal",
                               "--scenario", "challenge", "--max-steps", "20", "--episodes", "1", "--split", "train",
                               "--layout-offset", "900010", "--ensemble-config", str(config), "--world",
                               *map(str, paths), *extra, "--output", str(tmp_path / "bad")], capture_output=True, text=True)
        assert done.returncode == 2 and "fallback_action" in done.stderr, (extra, done.stderr)
```

### Delegation block (to Qwen): `_scripts/p11/t3_block.md`
Same four files, same rules; `a/` = HEAD after T3's red commit.
```diff
--- a/dreamnav/cli.py
+++ b/dreamnav/cli.py
@@ -24,6 +24,7 @@ def planner_args(parser):
     parser.add_argument("--disagreement-weight", type=float, default=0.0)
     parser.add_argument("--collision-weight", type=float, default=None)
     parser.add_argument("--valid-quorum", type=int, default=None)
+    parser.add_argument("--fallback-action", default="hover")
 
 
 def main():
@@ -138,7 +139,8 @@ def _main():
             config = EnvConfig(scenario=args.scenario, waypoints=args.waypoints, max_steps=args.max_steps)
         if hasattr(args, "horizon"):
             mpc = MPCConfig(horizon=args.horizon, candidates=args.candidates, elites=args.elites, iterations=args.iterations,
-                            collision_weight=args.collision_weight, valid_quorum=args.valid_quorum)
+                            collision_weight=args.collision_weight, valid_quorum=args.valid_quorum,
+                            fallback_action=args.fallback_action)
         if args.command == "collect":
             from .data import collect
             result = collect(args.data, config, args.split, args.transitions, args.seed, pilots=args.pilots, eval_only=args.eval_only)
--- a/dreamnav/config.py
+++ b/dreamnav/config.py
@@ -65,6 +65,7 @@ class MPCConfig:
     risk_threshold: float = 0.85
     collision_weight: float | None = None  # None -> the EnvConfig's collision_weight
     valid_quorum: int | None = None  # phase 11: None -> AND only; K -> AND, then K-of-members where AND finds nothing
+    fallback_action: str = "hover"  # phase 11 comparator: "best-mean" flies the best finite mean-score candidate
 
     def __post_init__(self):
         if self.horizon < 1 or self.iterations < 1 or not 2 <= self.elites <= self.candidates:
@@ -74,6 +75,10 @@ class MPCConfig:
         if self.valid_quorum is not None and (isinstance(self.valid_quorum, bool) or not isinstance(self.valid_quorum, int)
                                               or self.valid_quorum < 1):
             raise ValueError("valid_quorum must be None or an integer >= 1.")
+        if self.fallback_action not in ("hover", "best-mean"):
+            raise ValueError("fallback_action must be 'hover' or 'best-mean'.")
+        if self.fallback_action != "hover" and self.valid_quorum is not None:
+            raise ValueError("fallback_action 'best-mean' cannot be combined with valid_quorum.")
 
 
 def save_json(path, value):
--- a/dreamnav/evaluate.py
+++ b/dreamnav/evaluate.py
@@ -107,6 +107,8 @@ class Controller:
                                 "disagreement_weight": float(disagreement_weight)}
             if self.planner.config.valid_quorum is not None:
                 self.mpc_planner["valid_quorum"] = self.planner.config.valid_quorum
+            if self.planner.config.fallback_action != "hover":
+                self.mpc_planner["fallback_action"] = self.planner.config.fallback_action
             self.training_transitions = metadata[0]["train_transitions"]
             if name == "mpc+rule":
                 if rule_lead is None or rule_clearance is None:
@@ -266,6 +268,8 @@ def run_episode(env, controller, seed, video=None, realtime=False, steps=None, s
            "rule_hovers": getattr(controller, "rule_hovers", 0), "vetoed_steps": getattr(controller, "vetoed_steps", 0)}
     if controller.planner is not None and "quorum_rescue" in controller.planner.fallback_reasons:
         row["quorum_rescues"] = controller.planner.fallback_reasons["quorum_rescue"]
+    if controller.planner is not None and "best_mean" in controller.planner.fallback_reasons:
+        row["best_mean_picks"] = controller.planner.fallback_reasons["best_mean"]
     return row, np.asarray(env.trajectory)
 
 
@@ -326,8 +330,9 @@ def evaluate(config, output, controllers, world=None, ppo=None, mpc_config=None,
         raise ValueError("step_log needs stop_table")
     if validity_stats and (len(controllers) != 1 or controllers[0] not in MPC_CONTROLLERS):
         raise ValueError("validity_stats needs exactly one MPC controller")
-    if mpc_config is not None and len(controllers) != 1 and mpc_config.valid_quorum is not None:
-        raise ValueError("valid_quorum needs exactly one controller")
+    if mpc_config is not None and len(controllers) != 1 and (
+            mpc_config.valid_quorum is not None or mpc_config.fallback_action != "hover"):
+        raise ValueError("valid_quorum and fallback_action need exactly one controller")
     torch.set_num_threads(1)
     output = Path(output)
     output.mkdir(parents=True, exist_ok=True)
--- a/dreamnav/planner.py
+++ b/dreamnav/planner.py
@@ -55,6 +55,8 @@ class CEMPlanner:
                 raise ValueError(f"valid_quorum {quorum} exceeds the {members} members.")
             if disagreement_weight != 0:
                 raise ValueError("valid_quorum cannot be combined with a nonzero disagreement_weight.")
+        if self.config.fallback_action == "best-mean" and disagreement_weight != 0:
+            raise ValueError("fallback_action 'best-mean' cannot be combined with a nonzero disagreement_weight.")
         self.validity_rows = None
         self.device = next(self.model.parameters()).device
         self.generator = torch.Generator(device=self.device).manual_seed(seed)
@@ -73,6 +75,8 @@ class CEMPlanner:
         self.fallback_reasons = {"non_finite_observation": 0, "no_valid_candidate": 0, "risk_above_threshold": 0}
         if self.config.valid_quorum is not None:
             self.fallback_reasons["quorum_rescue"] = 0
+        if self.config.fallback_action == "best-mean":
+            self.fallback_reasons["best_mean"] = 0
         self.act_calls = 0
 
     @torch.inference_mode()
@@ -87,11 +91,12 @@ class CEMPlanner:
                 _, _, self.hiddens[i] = member.step(obs, act, self.hiddens[i])
         self.previous_action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
 
-    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon, stats=None):
+    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon, stats=None, finite_out=None):
         obs = observation[None].expand(n, -1)
         hidden = model.expand_hidden(hidden, n, horizon)
         score = torch.zeros(n, device=self.device)
         valid = torch.ones(n, dtype=torch.bool, device=self.device)
+        all_finite = torch.ones(n, dtype=torch.bool, device=self.device)
         survival = torch.ones(n, device=self.device)
         previous = self.previous_action[None].expand(n, -1)
         predictions, risks = [], []
@@ -122,6 +127,7 @@ class CEMPlanner:
                 if stats["hover_fail_k"] < 0 and bool(newly[1]):
                     stats["hover_fail_k"] = k
             valid &= finite & plausible
+            all_finite &= finite
             prediction = torch.nan_to_num(prediction)
             risk = torch.nan_to_num(risk, nan=1.)
             progress = obs[:, 41:44].norm(dim=-1) - prediction[:, 41:44].norm(dim=-1)
@@ -137,17 +143,20 @@ class CEMPlanner:
             predictions.append(prediction)
             risks.append(risk)
             obs, previous = prediction, actions[:, k]
+        if finite_out is not None:
+            finite_out.append(all_finite)
         return score, valid, predictions, risks
 
     @torch.inference_mode()
-    def _rollout(self, observation, actions, quorum=None, stats=None):
+    def _rollout(self, observation, actions, quorum=None, stats=None, pick=None):
         n, horizon, _ = actions.shape
         scores, valids, predictions, risks = [], [], [], []
-        member_stats = []
+        member_stats, finites = [], []
         for model, hidden, (a, b) in zip(self.models, self.hiddens, self.calibration):
             one = None if stats is None else {}
             score, valid, member_predictions, member_risks = self._member_rollout(
-                model, hidden, a, b, observation, actions, n, horizon, stats=one)
+                model, hidden, a, b, observation, actions, n, horizon, stats=one,
+                finite_out=None if pick is None else finites)
             scores.append(score)
             valids.append(valid)
             predictions.append(torch.stack(member_predictions, 1))
@@ -169,6 +178,13 @@ class CEMPlanner:
             valid = count >= quorum
             masked = torch.where(stacked, torch.stack(scores), torch.zeros((), device=self.device))
             score = masked.sum(0) / count.clamp_min(1)
+        if pick is not None:
+            # Phase 11 comparator pool: plain member-mean score, plausibility ignored, but only candidates whose
+            # forecasts and risks are finite under every member and whose first action is not all zero.
+            # torch.where, never a product: a masked score can be +-inf or NaN.
+            plain = torch.stack(scores).mean(0)
+            keep = torch.stack(finites).all(0) & torch.isfinite(plain) & (actions[:, 0] != 0).any(-1)
+            pick.append(torch.where(keep, plain, torch.full_like(plain, -torch.inf)))
         score[~valid] = -torch.inf
         if stats is not None:
             counts = torch.stack(valids).sum(0)
@@ -177,7 +193,7 @@ class CEMPlanner:
                           "member_valid": [int(v.sum()) for v in valids], "members": member_stats})
         return score, predictions[0], torch.stack(risks).mean(0)
 
-    def _search(self, obs, quorum=None, stats=None):
+    def _search(self, obs, quorum=None, stats=None, pick=None):
         cfg = self.config
         mean = self.mean.clone()
         std = torch.full_like(mean, .6)
@@ -188,10 +204,19 @@ class CEMPlanner:
             actions = (mean + std * noise).clamp(-1, 1)
             actions[0] = mean.clamp(-1, 1)
             actions[1].zero_()  # Include a hover candidate.
-            if quorum is None and stats is None:
+            pool = None if pick is None else []
+            if quorum is None and stats is None and pool is None:
                 scores, predictions, risks = self._rollout(obs, actions)
             else:
-                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum, stats=stats)
+                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum, stats=stats, pick=pool)
+            if pool is not None:
+                finite_count = int(torch.isfinite(pool[0]).sum())
+                if finite_count > 0:
+                    pick_ids = pool[0].topk(min(cfg.elites, finite_count)).indices
+                    top = int(pick_ids[0])
+                    if float(pool[0][top]) > pick.get("score", -float("inf")):
+                        pick.update(score=float(pool[0][top]), sequence=actions[top].clone(),
+                                    prediction=predictions[pick_ids[:8]].clone(), risk=float(risks[top, 0]))
             valid_count = int(torch.isfinite(scores).sum())
             if valid_count == 0:
                 continue
@@ -217,12 +242,16 @@ class CEMPlanner:
             return np.zeros(4, dtype=np.float32)
         obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
         stats = None if self.validity_rows is None else []
-        best_sequence, best_prediction, best_risk = self._search(obs, stats=stats)
+        pick = {} if self.config.fallback_action == "best-mean" else None
+        best_sequence, best_prediction, best_risk = self._search(obs, stats=stats, pick=pick)
         quorum = self.config.valid_quorum
         if best_sequence is None and quorum is not None and quorum < len(self.models):
             best_sequence, best_prediction, best_risk = self._search(obs, quorum=quorum)
             if best_sequence is not None:
                 self.fallback_reasons["quorum_rescue"] += 1
+        picked = best_sequence is None and bool(pick)
+        if picked:
+            best_sequence, best_prediction, best_risk = pick["sequence"], pick["prediction"], pick["risk"]
         if best_sequence is None:
             if stats is not None:
                 self.validity_rows.append(validity_row(self.act_calls - 1, stats))
@@ -239,4 +268,6 @@ class CEMPlanner:
             return np.zeros(4, dtype=np.float32)
         self.last_predictions = best_prediction.cpu().numpy()
         self.mean = torch.cat([best_sequence[1:], best_sequence[-1:]], 0)
+        if picked:
+            self.fallback_reasons["best_mean"] += 1
         return best_sequence[0].cpu().numpy()
```

### Acceptance
- 9 new tests pass; suite = T2 + 9. Diff equals the block's patch. Verified in scratch (rev 3, on top of the
  T1 + T2 patches): red at the T2 code = 9 × `TypeError: MPCConfig.__init__() got an unexpected keyword
  argument 'fallback_action'`; the rev 2 warm-start patch renamed to `best-mean` / `best_mean` /
  `best_mean_picks` fails 6 (incl. `test_best_mean_flies_from_a_cold_lock`); the rev 3 patch passes all 48 in
  `tests/test_ensemble.py` and the full suite (731 = 707 + 8 + 7 + 9).
- **No-flag ensemble identity at final code (rev 2, A4):** `_scripts/p11/t3_noflag.sh` flies the T0 reference
  command line with no new flag to `~/p11-smoke/t3/noflag`; `compare_golden.py ~/p11-smoke/ref/ens-a
  ~/p11-smoke/t3/noflag` passes (episodes.csv has no `quorum_rescues` / `best_mean_picks` column). This
  is the code path of every AND flight; the goldens cover singles only.
- After T3, `git diff 26e10d8 --stat -- dreamnav/` lists exactly `cli.py`, `config.py`, `evaluate.py`,
  `planner.py`.
- **Smoke 8** (`_scripts/p11/t3_smoke.sh`: T0 reference command + `--fallback-action best-mean` to
  `~/p11-smoke/t3/fb`): rc 0; `prefix_check.py ~/p11-smoke/ref/ens-a ~/p11-smoke/t3/fb` exit 0 (flight-level, rev 3a: episodes after the
  flight's first zero-row episode are not compared — the comparator itself draws nothing, but an episode it
  changes shifts the shared generator for the rest of the flight);
  `best_mean_picks` ≥ 0 per row and > 0 on at least one episode (episode 3 has 243 reference no-valid steps;
  if 0 everywhere → stop: the comparator would be inert, record and ask); per episode recorded:
  `best_mean_picks`, `fallbacks_no_valid`, `fallbacks_risk`, and the steps.csv count of non-zero `raw_a` rows
  after the first all-zero row (movement the comparator bought); `summary.json` `mpc_planner.fallback_action`
  = `"best-mean"`. Episode-3 S/C/T vs the reference recorded.
- Goldens again (`$G11/gru-B-t3`, `$G11/tfs-t3`) equal T0's; smoke 1 re-run at T3 HEAD still passes.

### Mutants (Claude, `/tmp/p11-t3`; verified in the scratch run while writing rev 3)
Killed: B1 forecast mask dropped (`keep = isfinite(plain)`); B2 zero-first-action exclusion dropped; B3
`plain * keep` product instead of `torch.where`; B4 last round only; B5 first round only; B6 counter
incremented before the risk check; B7 pick skips the risk check; B8 a flown pick also counts
`no_valid_candidate`; B9 pool restricted to AND-valid candidates. Equivalent (recorded, not a gap): B10 pool
from the AND-branch score before masking (`score.clone()`): identical while `disagreement_weight` = 0 and
no quorum, both enforced by refusals.

## T4 — `scripts/phase11_rules.py` (tests Claude, code Qwen)

### Interfaces
```text
flight(rows) -> {"S","C","T","no_valid","map"}       episodes.csv DictReader rows; "True"/"False" only; duplicate layout -> ValueError
f0(and_arm) -> {"and_timeouts", "testable": T >= 8}
f1(and_arm, ksel_arm) -> {..., "sum_timeouts": 4*ksel_T <= and_T, "each_timeouts": every ksel T <= 2,
                          "sum_no_valid": 4*ksel_nv <= and_nv, "holds"}
paired(and_flight, ksel_flight) -> {"ksel_only","and_only","p","and_ahead": p < .05 and and_only > ksel_only}
f2(and_arm, ksel_arm) -> {"gain","removed","sum_clause": 2*gain >= removed,"pairs","holds"}
f3(base, and_maps, ksel_maps) -> {"and","ksel","targets","holds"}   (phase10_rules.gap_closed; holds None = not testable)
nonempty_fraction(rows) -> Fraction | None ; f4(ea_rows, ge_rows) -> {"ea","ge","holds": both >= 4/5}
d0b(ea_rows) -> {"ea","passes": >= 1/2} ; k_select(k2_arm, k1_arm) -> 1 | 2 ; f6_read(and_arm, fb_arm, ksel_arm=None)
```
Arms are `{name: flight}` with identical name sets (else ValueError). Compounds reuse
`phase10_rules.compound` (no new compound function).

### Tests (literal; Claude creates `tests/test_phase11_rules.py`, commits red: `ModuleNotFoundError: phase11_rules`)
```python
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import phase11_rules as r  # noqa: E402


def fl(S, C, T, no_valid=0, smap=None):
    return {"S": S, "C": C, "T": T, "no_valid": no_valid, "map": smap if smap is not None else {}}


def smap(wins, n=150, start=0):
    """{layout: success} over layouts start..start+n-1; wins = the successful layouts."""
    wins = set(wins)
    return {start + k: (start + k) in wins for k in range(n)}


def row(layout, success="False", collision="False", timeout="False", no_valid="0"):
    return {"layout_id": str(layout), "success": success, "collision": collision, "timeout": timeout,
            "fallbacks_no_valid": no_valid}


def test_flight_counts_rows():
    rows = [row(5, success="True", no_valid="2"), row(6, collision="True"), row(7, timeout="True", no_valid="240")]
    assert r.flight(rows) == {"S": 1, "C": 1, "T": 1, "no_valid": 242, "map": {5: True, 6: False, 7: False}}
    with pytest.raises(ValueError):
        r.flight([row(5, success="true")])
    with pytest.raises(ValueError):
        r.flight([row(5), row(5)])


def test_names_must_match():
    with pytest.raises(ValueError):
        r.f1({"E-a": fl(0, 0, 4)}, {"E-c": fl(0, 0, 1)})
    with pytest.raises(ValueError):
        r.f1({}, {})


def test_f0_floor_is_eight():
    assert r.f0({"E-a": fl(0, 0, 5), "E-c": fl(0, 0, 3)}) == {"and_timeouts": 8, "testable": True}
    assert r.f0({"E-a": fl(0, 0, 4), "E-c": fl(0, 0, 3)})["testable"] is False


def test_f1_boundaries():
    and_arm = {"E-a": fl(0, 0, 10, 5778), "E-c": fl(0, 0, 10, 5778)}
    good = {"E-a": fl(0, 0, 2, 1444), "E-c": fl(0, 0, 2, 1445)}      # 4*4 <= 20 timeouts, 4*2889 <= 11556
    assert r.f1(and_arm, good)["holds"] is True
    edge = r.f1(and_arm, {"E-a": fl(0, 0, 2, 1444), "E-c": fl(0, 0, 3, 1445)})     # 4*5 <= 20, but E-c 3 > 2
    assert edge["sum_timeouts"] is True and edge["each_timeouts"] is False and edge["holds"] is False
    assert r.f1(and_arm, {"E-a": fl(0, 0, 3, 1444), "E-c": fl(0, 0, 3, 1445)})["sum_timeouts"] is False   # 4*6 > 20
    many = {"E-a": fl(0, 0, 10, 5778), "E-c": fl(0, 0, 10, 5778), "G-E": fl(0, 0, 0, 0)}
    split = {"E-a": fl(0, 0, 0, 0), "E-c": fl(0, 0, 3, 0), "G-E": fl(0, 0, 0, 0)}   # sum 3 ok, E-c 3 > 2
    assert r.f1(many, split)["each_timeouts"] is False and r.f1(many, split)["sum_timeouts"] is True
    nv = r.f1(and_arm, {"E-a": fl(0, 0, 2, 1444), "E-c": fl(0, 0, 2, 1446)})     # 4*2890 > 11556
    assert nv["sum_no_valid"] is False and nv["holds"] is False


def test_f2_sum_clause_boundary_and_mcnemar_direction():
    base = smap(range(100))
    and_arm = {"E-a": fl(100, 30, 20, smap=base)}
    gain7 = {"E-a": fl(107, 37, 6, smap=smap(range(107)))}            # gain 7, removed 14: 2*7 >= 14
    assert r.f2(and_arm, gain7)["sum_clause"] is True and r.f2(and_arm, gain7)["holds"] is True
    gain6 = {"E-a": fl(106, 38, 6, smap=smap(range(106)))}            # 12 < 14
    assert r.f2(and_arm, gain6)["sum_clause"] is False
    behind = {"E-a": fl(100, 30, 20, smap=smap(range(10, 100)) | {k: True for k in range(140, 150)})}
    assert r.f2(and_arm, behind)["pairs"]["E-a"]["and_ahead"] is False   # 10/10: not significant
    lost = {"E-a": fl(90, 40, 20, smap=smap(range(10, 100)))}         # 0 ksel-only / 10 and-only, p ~ 0.002
    out = r.f2({"E-a": fl(90, 30, 20, smap=base)}, lost)
    assert out["sum_clause"] is True and out["pairs"]["E-a"]["and_ahead"] is True and out["holds"] is False
    won = {"E-a": fl(110, 20, 20, smap=smap(range(110)))}             # ksel ahead is never "and_ahead"
    assert r.f2({"E-a": fl(110, 20, 20, smap=base)}, won)["pairs"]["E-a"]["and_ahead"] is False
    with pytest.raises(ValueError):
        r.f2(and_arm, {"E-a": fl(100, 30, 20, smap=smap(range(100), n=149))})


def test_f3_targets_only_the_open_gaps():
    gru = {0: smap(range(120)), 1: smap(range(120)), 2: smap(range(120))}
    and_maps = {"E-a": smap(range(110)), "E-c": smap(range(115))}   # gaps 10 (open) and 5 (closed)
    out = r.f3(gru, and_maps, {"E-a": smap(range(10, 123)), "E-c": smap(range(100))})
    assert out["targets"] == ["E-a"] and out["holds"] is True       # E-c's Ksel is not judged
    assert r.f3(gru, and_maps, {"E-a": smap(range(10, 121)), "E-c": smap(range(115))})["holds"] is False   # gap 9
    closed = {"E-a": smap(range(118)), "E-c": smap(range(115))}
    assert r.f3(gru, closed, closed)["holds"] is None


def vrows(nonempty, total):
    return [{"n_any": "3" if k < nonempty else "0"} for k in range(total)]


def test_f4_and_d0b_thresholds():
    assert r.nonempty_fraction(vrows(79, 100)) == Fraction(79, 100)
    assert r.nonempty_fraction([]) is None
    assert r.f4(vrows(80, 100), vrows(4, 5))["holds"] is True
    assert r.f4(vrows(79, 100), vrows(4, 5))["holds"] is False
    assert r.f4(vrows(80, 100), vrows(3, 5))["holds"] is False
    with pytest.raises(ValueError):
        r.f4([], vrows(4, 5))
    assert r.d0b(vrows(50, 100))["passes"] is True
    assert r.d0b(vrows(49, 100))["passes"] is False
    with pytest.raises(ValueError):
        r.d0b([])


def test_k_select_order():
    k2 = {"E-a": fl(100, 20, 30), "E-c": fl(90, 30, 30)}
    assert r.k_select(k2, {"E-a": fl(101, 50, 0), "E-c": fl(90, 60, 0)}) == 1     # more successes wins
    assert r.k_select(k2, {"E-a": fl(99, 0, 0), "E-c": fl(90, 0, 0)}) == 2
    assert r.k_select(k2, {"E-a": fl(100, 19, 0), "E-c": fl(90, 30, 0)}) == 1     # tie: fewer collisions
    assert r.k_select(k2, {"E-a": fl(100, 20, 0), "E-c": fl(90, 30, 0)}) == 2     # full tie: K2


def test_f6_read_labels():
    and_arm = {"E-a": fl(0, 0, 12), "E-c": fl(0, 0, 8)}
    def read(k_t, fb_t):
        return r.f6_read(and_arm, {"E-a": fl(0, 0, fb_t), "E-c": fl(0, 0, 0)},
                         {"E-a": fl(0, 0, k_t), "E-c": fl(0, 0, 0)})["read"]
    assert read(0, 0) == "movement suffices"          # removed_k 20, removed_fb 20
    assert read(0, 1) == "inconclusive"               # 20 vs 19
    assert read(0, 10) == "favours aggregation"       # 20 vs 10
    assert read(0, 9) == "inconclusive"               # 20 vs 11
    assert read(12, 0) == "movement suffices"         # removed_k 8, removed_fb 20
    assert read(20, 0) == "inconclusive"              # removed_k 0
    out = r.f6_read(and_arm, {"E-a": fl(0, 0, 2), "E-c": fl(0, 0, 0)})
    assert out == {"removed_k": None, "removed_fb": 18, "read": "fb only"}
```

### Delegation block (to Qwen): `_scripts/p11/t4_block.md`
Create `scripts/phase11_rules.py` with exactly this content; touch nothing else.
```python
"""Phase 11 pre-registered decision rules (spec §4 and Decisions 2026-12-02). A flight is the dict built by
flight(): {"S": int, "C": int, "T": int, "no_valid": int, "map": {layout_id: bool}}. Arms are dicts
name -> flight with the same names (e.g. "E-a", "E-c", "G-E")."""
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nav_compare import mcnemar_exact  # noqa: E402
from phase10_rules import gap_closed  # noqa: E402


def flight(rows) -> dict:
    """rows = csv.DictReader rows of one episodes.csv (strings). success/collision/timeout are "True"/"False";
    any other value -> ValueError. no_valid = sum of int(fallbacks_no_valid). Duplicate layout_id -> ValueError."""
    def flag(value):
        if value not in ("True", "False"):
            raise ValueError(f"not a bool: {value!r}")
        return value == "True"
    out = {"S": 0, "C": 0, "T": 0, "no_valid": 0, "map": {}}
    for row in rows:
        layout = int(row["layout_id"])
        if layout in out["map"]:
            raise ValueError(f"duplicate layout {layout}")
        success, collision, timeout = flag(row["success"]), flag(row["collision"]), flag(row["timeout"])
        out["S"] += success
        out["C"] += collision
        out["T"] += timeout
        out["no_valid"] += int(row["fallbacks_no_valid"])
        out["map"][layout] = success
    return out


def _names(*arms):
    """The shared sorted name list; ValueError if the arms' name sets differ or are empty."""
    names = sorted(arms[0])
    if not names or any(sorted(arm) != names for arm in arms):
        raise ValueError("arms must name the same flights")
    return names


def _total(arm, key):
    return sum(f[key] for f in arm.values())


def f0(and_arm) -> dict:
    total = _total(and_arm, "T")
    return {"and_timeouts": total, "testable": total >= 8}


def f1(and_arm, ksel_arm) -> dict:
    _names(and_arm, ksel_arm)
    and_t, ksel_t = _total(and_arm, "T"), _total(ksel_arm, "T")
    and_nv, ksel_nv = _total(and_arm, "no_valid"), _total(ksel_arm, "no_valid")
    sum_t = 4 * ksel_t <= and_t
    each_t = all(f["T"] <= 2 for f in ksel_arm.values())
    sum_nv = 4 * ksel_nv <= and_nv
    return {"and_timeouts": and_t, "ksel_timeouts": ksel_t, "and_no_valid": and_nv, "ksel_no_valid": ksel_nv,
            "sum_timeouts": sum_t, "each_timeouts": each_t, "sum_no_valid": sum_nv,
            "holds": sum_t and each_t and sum_nv}


def paired(and_flight, ksel_flight) -> dict:
    """McNemar on the shared layouts; ValueError if the layout sets differ. b = ksel-only successes,
    c = and-only successes; and_ahead = p < 0.05 and c > b."""
    if sorted(and_flight["map"]) != sorted(ksel_flight["map"]):
        raise ValueError("flights must share their layouts")
    b = sum(ksel_flight["map"][k] and not and_flight["map"][k] for k in and_flight["map"])
    c = sum(and_flight["map"][k] and not ksel_flight["map"][k] for k in and_flight["map"])
    p = mcnemar_exact(b, c)
    return {"ksel_only": b, "and_only": c, "p": p, "and_ahead": p < 0.05 and c > b}


def f2(and_arm, ksel_arm) -> dict:
    names = _names(and_arm, ksel_arm)
    gain = _total(ksel_arm, "S") - _total(and_arm, "S")
    removed = _total(and_arm, "T") - _total(ksel_arm, "T")
    sum_clause = 2 * gain >= removed
    pairs = {name: paired(and_arm[name], ksel_arm[name]) for name in names}
    none_ahead = not any(p["and_ahead"] for p in pairs.values())
    return {"gain": gain, "removed": removed, "sum_clause": sum_clause, "pairs": pairs,
            "holds": sum_clause and none_ahead}


def f3(base, and_maps, ksel_maps) -> dict:
    """base = {seed: map} (gru-B s0-2); and_maps/ksel_maps = {name: map} for E-a and E-c.
    target = names whose AND flight is not gap_closed; holds None (not testable) when no target,
    else every target's Ksel flight is gap_closed."""
    names = _names(and_maps, ksel_maps)
    and_closed = {name: gap_closed(base, {0: and_maps[name]}) for name in names}
    ksel_closed = {name: gap_closed(base, {0: ksel_maps[name]}) for name in names}
    targets = [name for name in names if not and_closed[name]["closed"]]
    holds = None if not targets else all(ksel_closed[name]["closed"] for name in targets)
    return {"and": and_closed, "ksel": ksel_closed, "targets": targets, "holds": holds}


def nonempty_fraction(rows):
    """Fraction of validity.csv rows with int(n_any) >= 1; None when there are no rows."""
    rows = list(rows)
    if not rows:
        return None
    return Fraction(sum(int(row["n_any"]) >= 1 for row in rows), len(rows))


def f4(ea_rows, ge_rows) -> dict:
    ea, ge = nonempty_fraction(ea_rows), nonempty_fraction(ge_rows)
    if ea is None or ge is None:
        raise ValueError("F4 needs validity rows for E-a and G-E")
    return {"ea": ea, "ge": ge, "holds": ea >= Fraction(4, 5) and ge >= Fraction(4, 5)}


def d0b(ea_rows) -> dict:
    ea = nonempty_fraction(ea_rows)
    if ea is None:
        raise ValueError("D0b needs validity rows for E-a")
    return {"ea": ea, "passes": ea >= Fraction(1, 2)}


def k_select(k2_arm, k1_arm) -> int:
    """Higher summed successes; tie -> fewer summed collisions; tie -> 2."""
    _names(k2_arm, k1_arm)
    s2, s1 = _total(k2_arm, "S"), _total(k1_arm, "S")
    if s1 != s2:
        return 1 if s1 > s2 else 2
    return 1 if _total(k1_arm, "C") < _total(k2_arm, "C") else 2


def f6_read(and_arm, fb_arm, ksel_arm=None) -> dict:
    """Descriptive comparator read (spent span, E-a + E-c). ksel_arm None (K0 dropped) -> read "fb only"."""
    _names(and_arm, fb_arm)
    removed_fb = _total(and_arm, "T") - _total(fb_arm, "T")
    if ksel_arm is None:
        return {"removed_k": None, "removed_fb": removed_fb, "read": "fb only"}
    _names(and_arm, ksel_arm)
    removed_k = _total(and_arm, "T") - _total(ksel_arm, "T")
    if removed_k <= 0:
        read = "inconclusive"
    elif removed_fb >= removed_k:
        read = "movement suffices"
    elif 2 * removed_fb <= removed_k:
        read = "favours aggregation"
    else:
        read = "inconclusive"
    return {"removed_k": removed_k, "removed_fb": removed_fb, "read": read}
```

### Acceptance
9 tests pass; suite = T3 + 9. **Real-data fixtures before Part 20 (rev 2, A2; spec §4 says a failing
known-good fixture revises the rule *before* Part 20, so this cannot wait for T11):** Claude's
`_scripts/p11/t4_fixtures.py` (after `qwen_run.sh` has restored `runs/`) builds flights with
`phase11_rules.flight` from `runs/phase10/{ens-a-B,ens-c-B,gru-ens-B,gru-B-seed0..2,tf-small-seed0..2-B,ens-b-B}/episodes.csv`
and asserts, literally: AND (S, C, T, no_valid) = E-a (125, 17, 8, 4109), E-c (123, 20, 7, 3497), G-E
(135, 10, 5, 3950) (also proves the `success`/`collision`/`timeout`/`fallbacks_no_valid` column names);
`f0(AND)` = {20, testable}; `f1(AND, AND).holds` False; `f1(AND, gru-B s0→E-a, s1→E-c, s2→G-E).holds` True;
`f2(AND, gru stand-in)`: gain 18, removed 20, holds True, pairs (ksel_only, and_only) = E-a (17, 18),
E-c (21, 12), G-E (15, 5), G-E p < 0.05 with `and_ahead` False; `f2(AND, tf-small s0–2).sum_clause` False;
the synthetic McNemar known-bad of spec §4 (E-a 10 AND successes → failures, E-c 10 AND failures →
successes, timeouts unchanged) → `sum_clause` True, E-a `and_ahead` True, `holds` False; `f3` with E-a →
targets ["E-a"]; `gap_closed(gru maps, {0: ens-b-B map})["closed"]` True; F4 synthetic 79/100 → False,
80/100 → True. All verified in scratch while writing rev 2 except the synthetic McNemar and F4 rows (built
in the script). The E-c pair is (21, 12), not spec §4's "12/21" (order typo, spec erratum in its
plan-review clarifications). Exit 0 and the printed table go in the row; a failure stops before T7.
Mutants (`/tmp/p11-t4`, all 12 killed in the scratch run): F2 `>=` → `>`;
F4 4/5 → 3/4; F6 `>=` → `>` and `<=` → `<`; F1 each-≤ 2 → ≤ 3; D0b `>=` → `>`; k_select tie → K1; McNemar
without the direction; F0 `>=` → `>`; F1 no-valid `<=` → `<`; F3 judged over all names; F6 `removed_k <= 0`
→ `< 0`.

## T5 — flight tooling (Claude)

`_scripts/p11/fly.sh NAME` = p10's with `pred.inc` (p11), `OUT=$R11/<stage>/$NAME`, logs `~/p11-logs`.
Routing table (anything else → exit 8); `CKPT` / `EXTRA`:

| Name | CKPT | OFFSET | EXTRA (after `--ensemble-config $R10/ens/<E>/ensemble.json` for ensembles) | OUT |
|---|---|---|---|---|
| `ens-a-D0`, `ens-c-D0`, `gru-ens-D0` | `$EA` / `$EC` / `$GE` | 400000 | `--validity-stats` | `$R11/d0/` |
| `ens-a-FB`, `ens-c-FB` | `$EA` / `$EC` | 400000 | `--fallback-action best-mean` | `$R11/k0/` |
| `ens-{a,c}-K2`, `ens-{a,c}-K1` | `$EA` / `$EC` | 400000 | `--valid-quorum 2` / `--valid-quorum 1` | `$R11/k0/` |
| `gru-B-seed[012]` | `$L5/seed$s/world-cal.pt` | 410000 | — | `$R11/` |
| `ens-a-AND`, `ens-c-AND`, `gru-ens-AND` | `$EA` / `$EC` / `$GE` | 410000 | — | `$R11/` |
| `ens-a-KSEL`, `ens-c-KSEL`, `gru-ens-KSEL` | as AND | 410000 | `--valid-quorum $K` where `K=$($PY "$S/ksel.py")` (rev 2: WSL has no `jq`); missing file → exit 4 | `$R11/` |

Everything else as phase 10 `fly.sh` (`mpc+subgoal`, `--stop-table`, `--step-log`, `--episodes 150`,
refusals 3/4/5/6/8, `DRY=1`, `SMOKE=1` → offset 950000, 5 episodes, `~/p11-smoke/fly/$NAME`).

`_scripts/p11/ksel.py` (rev 2, A6; the frozen K is read from the commit, not from a mutable file): reads
`$R11/k0/ksel.json` and `git show <KSEL commit>:docs/phases/11-ens-fallback/artifacts/ksel.json` (the KSEL
commit SHA hard-coded in `ksel.py` when T9 closes; placeholder `NONE` until then → exit 4); exits 4 unless
both exist, are byte-equal, and `ksel` ∈ {1, 2}; prints K. Known-good: a fixture pair; known-bads: missing
file, a copy with `ksel` 3, a copy differing from the artifact by one byte → exit 4 each.

**Order (rev 2, A5):** `pred.inc` is sourced by `fly.sh` before it flies, also under `SMOKE=1`, and `PRED`
does not exist until T7 — so T5 closes on `DRY=1` / `route_check.sh` / guard known-goods and known-bads
only; the `SMOKE=1` flights below run as T7 step 2, after the `PRED` commit.

`_scripts/p11/check_flight.py <dir> <first> <n> <controller> <ckpt>... [--ensemble-config J]
[--valid-quorum K] [--validity-stats] [--fallback-action A]` = p10's plus: `mpc_config.valid_quorum` == K
(None if absent) and `mpc_planner.valid_quorum` present iff K; `mpc_config.fallback_action` == A (default
`hover`) and `mpc_planner.fallback_action` present iff not hover; `episodes.csv` last column
`quorum_rescues` iff K, `best_mean_picks` iff best-mean; `validity.csv` exists iff `--validity-stats`
and its per-episode row counts equal `fallbacks_no_valid`. Known-good: the T1/T2/T3 smoke dirs with their
flags; known-bads: q2 smoke checked with `--valid-quorum 1`; stats smoke with one `validity.csv` row
deleted (copy); fb smoke checked without `--fallback-action`.

`_scripts/p11/d0a_check.py NEW REF` (D0a): `compare_golden.py`-equivalent on `episodes.csv` (all
non-timing columns) and `steps.csv`; prints `D0A pass` or the first differing (episode, step, column).
Known-good: REF vs itself; known-bad: a copy with one `success` flipped.

`route_check.sh`: `DRY=1` for all 18 names + `ens-a-K3` (smoke-only, → exit 8) against a literal expected
table; `ens-a-KSEL` without `ksel.json` → exit 4. `fly_batch.sh <names.txt>` = p10's (four at a time,
`skip.txt`, `check_flight` with the routed EXTRA). Smokes (run in T7 step 2): `SMOKE=1` for `ens-a-AND`,
`ens-a-D0`, `ens-a-FB`, `ens-a-K2`, `gru-B-seed0` (each passes `check_flight` on 1950000 5), plus (rev 2,
A4/A7) `compare_golden.py ~/p11-smoke/ref/ens-a` against the `ens-a-AND` and `ens-a-D0` smoke dirs (byte-
identical: same courses as the T0 reference) and `prefix_check.py ~/p11-smoke/ref/ens-a` against the
`ens-a-FB` and `ens-a-K2` smoke dirs (exit 0); refusal known-bads (existing output → 3, dirty `scripts/` →
5, fake `PRED` → 6). Commit `Phase 11 T5 flight tooling` (artifacts + row).

`_scripts/p11/prefix_runs.sh` (rev 2, A7; used in T8–T10): `prefix_check.py REF NEW` for a list of
(REF, NEW) dirs, prints one line per pair + the summed `first_zero_step` count; any exit 1 → batch result
"prefix broken" → stop and ask (the tier / comparator invariant failed at scale). Rev 3a: the check is
flight-level, so per pair it covers only the episodes up to the flight's first no-valid step; `prefix_runs.sh`
also prints, per pair, the number of episodes compared (that episode's index + 1) so the coverage is visible
in the T8–T10 rows.

## T6 — register span 1410000–1410149 (Claude)

As phase 10 T4 with `(1410000, 1410149)`, name `"phase 11 ens-fallback courses"`:
red test `tests/test_phase11_ranges.py` (`KeyError: (1410000, 1410149)`); `span_smoke.py` →
`150/150 generate with a route` (known-bad `layout + 1` fails; a generation failure → stop and ask, spec
R11); `register_ranges.py` (CRLF, each anchor once) adds the `planned-ranges.json` row after 1400000's,
the `seed-ranges.md` table row `| 1410000–1410149 | val | challenge | phase 11 ens-fallback courses |` and the
sentence "1410000–1410149 (val, challenge) are the phase 11 courses: flown in arm B by the GRU seeds 0–2
and the E-a, E-c and G-E ensembles (AND and the K0-selected quorum), never logged to `data/`."
`check_ranges.py data --retired data/flights` exit 0. **Smoke 7**: `evaluate` on offset 410000 with
`--episodes 1 --max-steps 5 --output /tmp/p11-span` is accepted. Suite = T4 + 1. Commit `Register phase 11 courses`.

## T7 — predictions Part 20 (Claude)

`_scripts/p11/add_part20.py` appends `## Part 20 — ensemble no-valid locks (committed <date>, before any
D0, FB, K0 or fresh flight)`: set-up paragraph (both spans and offsets, the 18 names with checkpoints,
ensemble configs, flags, the drop rule verbatim from this plan, spec SHA, rules SHA = T4's code commit),
then spec §4 **and** "Decisions 2026-12-02" **verbatim** (each checked as a byte substring of the spec).
Asserts the last `## Part` is 19 and "Part 20" absent; keeps CRLF. Commit `Register predictions for phase
11`; SHA → `PRED` row, `pred.inc`, `score11.py`, `d0_read.py`. Acceptance: `git diff PRED~1 PRED --stat`
lists only `predictions.md`; `P11_KGB=1 P11_FAKE_PRED=<parentless sha>` → exit 6. Part 20's set-up
paragraph also states (rev 2): the G-E pair drop semantics of drop rule 2; `quorum_rescue` = tier-found
steps (A3); `best_mean` = steps that flew a pick (after the risk check; rev 3); F6's rev 3 caveats (spec
Decisions, Q5 rev 3), and the T3 review minors: a risk-vetoed pick counts only `risk_above_threshold` (hovered picks
bounded by `fallbacks_risk` FB − AND); `best_mean` counts the planner's returned action, not proof the drone
moved under a veto controller — every phase 11 flight is `mpc+subgoal` (no veto), so there it is the flown action.
Step 2 (rev 2, A5): T5's `SMOKE=1` flights and refusal known-bads, as listed in T5; results in T5's row
(T5's status flips to done here). No T8 launch until step 2 passes.

## T8 — batch 1: D0 ×3 + FB ×2 (Claude)

1. `t8_names.txt` = `ens-a-D0`, `ens-c-D0`, `ens-a-FB`, `ens-c-FB`, `gru-ens-D0`. Launch `fly_batch.sh`
   (run_in_background); row: launch time, deadline = launch + 2 h 10 min (estimate 80–100 min: two waves).
2. Each passes `check_flight.py <dir> 1400000 150 mpc+subgoal <ckpt…> <EXTRA>`.
3. **D0a** (determinism): `d0a_check.py $R11/d0/ens-a-D0 $R10/ens-a-B`, same for `ens-c-D0`/`ens-c-B`,
   `gru-ens-D0`/`gru-ens-B`. A mismatch → triage per spec §3.3 (re-fly the first differing course without
   stats, `SMOKE`-style, to `/tmp/p11-d0a`); unresolved → stop and ask (K0 compares against phase 10).
4. `_scripts/p11/d0_read.py` (refuses without `PRED`): `phase11_rules.d0b(E-a rows)`, `f4(E-a, G-E rows)`,
   per-term / per-member shares, `n_two` fraction (K2 proxy), hover `fail_k` distribution, lock start
   steps; writes `$R11/d0/d0.json` + artifact copy. Known-good: the real files; known-bad: E-a's file
   replaced by a copy with every `n_any` set to 0 → `d0b.passes` false. **T2 review note (minor 1):** a
   non-finite candidate is also counted under `goal_jump`/`speed`/`lidar_low`/`lidar_high` (the per-term
   counts do not exclude it), so `d0_read.py` attributes non-finite candidates to `nonfinite` first and reports
   the other per-term counts as *including* them (never sums the five terms as a partition).
   **T3 review note:** with `--validity-stats`, a step that flies (or risk-hovers) a best-mean pick writes no
   validity row, so a FB flight's `validity.csv` undercounts AND no-valid steps — D0 reads only the D0
   (no-comparator) flights' `validity.csv`; never use FB's as a count of AND no-valid steps.
5. FB: S/C/T, `fallbacks_no_valid`, `fallbacks_risk`, `best_mean_picks` recorded; FB never gates anything. Rev 2 (A7):
   `prefix_runs.sh` with (`$R10/ens-a-B`, `$R11/k0/ens-a-FB`), (`$R10/ens-c-B`, `$R11/k0/ens-c-FB`) must
   exit 0 (stop and ask otherwise); recorded per flight: number of AND-lock courses (phase 10 timeout
   episodes with ≥ 100 no-valid steps) on which FB flew ≥ 1 pick (`best_mean_picks` > 0)
   — if 0 for both flights, F6 is reported as "comparator inert on the lock courses", not as a label.
6. **D0b fails** → drop T9 and T10 (rule 1), go to T11. Commit `Phase 11 D0 and comparator flights` (d0.json
   artifact + row).

## T9 — K0 ×4 and Ksel freeze (Claude)

`t9_names.txt` = `ens-a-K2`, `ens-a-K1`, `ens-c-K2`, `ens-c-K1`; deadline launch + 1 h 20 min. Each passes
`check_flight` with its `--valid-quorum`. `_scripts/p11/k0_select.py`: `phase11_rules.k_select({E-a, E-c K2},
{E-a, E-c K1})` → writes `$R11/k0/ksel.json` = `{"ksel": K, "k2": {...}, "k1": {...}, "and": {...}}` (AND =
phase 10 `ens-{a,c}-B`), the recorded early read (K0 timeouts vs AND; not a prediction). Known-bad:
swapped arguments on a fixture where K1 wins → returns 2 → caught by the literal fixture assertion.
Rev 2: `k0_select.py` refuses (exit 3, nothing written) if `$R11/k0/ksel.json` already exists; before it
runs, `prefix_runs.sh` with (`$R10/ens-{a,c}-B`, `$R11/k0/ens-{a,c}-K{1,2}`) (4 pairs) must exit 0.
Commit `Freeze phase 11 Ksel` (ksel.json artifact at `docs/phases/11-ens-fallback/artifacts/ksel.json` +
row); then hard-code that commit's SHA in `_scripts/p11/ksel.py` and commit `Pin phase 11 Ksel commit`
(KSEL row: K and both SHAs). `DRY=1 fly.sh ens-a-KSEL` prints `--valid-quorum <K>`; never revised after.

## T10 — fresh flights ×9 (Claude)

`t10_names.txt`, in this order: `gru-B-seed0`, `gru-B-seed1`, `gru-B-seed2`, `ens-a-AND`, `ens-a-KSEL`,
`ens-c-AND`, `ens-c-KSEL`, `gru-ens-AND`, `gru-ens-KSEL`. Deadline = launch + 2 h 45 min (rule 2).
`t10_check.sh` (as p10 `t9_check`): every flight passes `check_flight.py <dir> 1410000 150 mpc+subgoal …`;
one shared sorted layout list; summary rates match the rows; known-good = T8's dirs; known-bads: a smoke
dir → rc 1; a flipped success → rc 1. Rev 2 (A7): `prefix_runs.sh` with (`$R11/<E>-AND`, `$R11/<E>-KSEL`) for
each flown ensemble pair must exit 0 — the tier invariant on 150 fresh courses; stop and ask otherwise.

## T11 — score, results, gates (Claude)

1. `_scripts/p11/score11.py` (refuses without `PRED`, exit 6, nothing written — **spec smoke 6**):
   F0–F4 via `phase11_rules`; F5 descriptive (G-E Ksel vs `gru-B` via `cross_pairings`, `fallbacks_risk`,
   rescue rate `quorum_rescues / (quorum_rescues + fallbacks_no_valid)` = tier-found share of AND-no-valid
   steps, reported beside `fallbacks_risk` Ksel − AND (rev 2, A3), collisions on AND lock courses);
   F6 via `f6_read` (spent span; `ksel_arm` = the K0 flights with K = Ksel; None if K0 dropped; printed with
   the bounded-movement caveat (T3 review: hovered picks ≤ `fallbacks_risk` FB − AND; `best_mean` = returned
   action, = flown only because every phase 11 flight is `mpc+subgoal`) and, if T8 step 5 found the comparator inert on the lock courses, as
   "comparator inert" instead of the label); compounds
   via `phase10_rules.compound`. **T4 review (literal):** map F3 `holds` None → `"not testable"` before calling
   `phase10_rules.compound` (never pass None into it); F6 also reports, per ensemble (E-a, E-c), the FB-vs-AND
   McNemar via `phase11_rules.paired(and_flight, fb_flight)` (ksel_only = FB-only successes, and_only, p) beside the label. `--selftest` = spec §4's pre-registered fixtures on real phase 10 data
   (F1/F2/F3/F0/F4 known-good and known-bad as listed there, stand-in pairing s0→E-a, s1→E-c, s2→G-E) plus
   F6 on a synthetic triple per label; every fixture must score as stated (if not, stop: the rule is wrong).
   Mutants: F1 ¼ → ⅓; F2 McNemar direction dropped; F3 against E-b instead of E-c; F6 label swap — killed.
2. `results.md`, `artifacts/score.json`, Part 20 outcomes appended (CRLF).
3. Gates: full suite green (T0 + 31, rev 2: 8 + 7 + 6 + 9 + 1; recorded; as built: T0 707 + 8 + 7 + 9 + 11 = 742 after T4); goldens `$G11/gru-B-final` = `$G10/gru-B-final`,
   `$G11/tfs-final` = `$G10/tfs-final` (**spec smoke 5**), and the no-flag E-a smoke re-flown at final HEAD
   equal to `~/p11-smoke/ref/ens-a` (rev 2, A4); `git diff 26e10d8 --stat -- dreamnav/` = the four
   files; `ast_same.py 3895c50 dreamnav/config.py EnvConfig config_dict save_json`,
   `dreamnav/evaluate.py validate_config step_row ece reliability evaluate_world`,
   `dreamnav/route_subgoals.py RouteSubgoalController`, `dreamnav/planner.py observe_transition` — exit 0
   each; `check_ranges.py data --retired data/flights` exit 0; **port-guard (rev 2, A8):** the guard is
   `python "C:/Users/Palomar/Documents/Individual Projects/tools/port-guard.py"` (CLAUDE.md's
   "`Individual Projects`" is under `Documents`); it scans only projects registered in that folder's
   `PORTS.md`, and this project (on the Desktop, unregistered) opens no ports — so the gate is: the guard's
   output names no line from this repo (findings elsewhere recorded, not fixed), **and**
   `git diff 26e10d8 -- dreamnav scripts | grep -nE "^\+.*(localhost|127\.0\.0\.1|port=|\.bind\(|http\.server)"`
   prints nothing (known-bad: the same grep on a one-line fixture diff `+    app.run(port=5000)` prints
   it); status clean except `?? .claude/`. Handoff docs and memory updated; merge to local main only after
   the user approves.

## Time

Code T0–T4 ≈ 4–5 h (three delegations + reviews + smokes, each smoke 5 E-a courses ≈ 3–6 min). T5–T7 ≈ 1.5 h.
Flights: T8 80–100 min, T9 45–60 min, T10 80–100 min ≈ 3.5–4.5 h wall-clock (18 flights, four at a time).
T11 ≈ 1.5 h. Phase total ≈ 10–12 h.

## Deviations / takeovers

- T1 (Rev 3a): Claude restored the blank line above `class CEMPlanner` that the T1 patch removed (review ruling 2); `ast_same.py` extended to `Class.method` names (`79db1b2`).
- T4 (review fixes, Claude): `flight` requires exactly 150 rows and exactly one of success/collision/timeout per row; `paired` requires exactly 150 layouts per map; `f3` raises unless names ⊆ {E-a, E-c}; tests: `test_flight_counts_rows` rewritten to 150 rows (`full()` pad), new `test_flight_needs_150_rows_and_one_outcome`, `test_paired_needs_150_layouts`, f3 name-set and `n_any` "1" rows (T4 tests 9 → 11); `t4_fixtures.py` + f3 holds True (E-a AND vs ens-b-B) / False (AND vs AND).
- T5 (Claude): `check_flight.py` treats an absent `mpc_config.fallback_action` as hover (pre-T3 smokes, like absent `valid_quorum` → None); `ksel.py --pair RUN ART` is a fixture-only mode (default mode reads git `KSEL`); `route_check.sh` checks the 3 KSEL names as exit-4 refusals until `ksel.py` prints K, then as the AND row + `--valid-quorum K`; `ens-a-K3` is an unknown name (exit 8) in every mode.
- T2: the block's planner.py first hunk was rebased by Claude onto that restored blank line (context `@@ -5,7 +5,31 @@`, one extra blank context line; no `+`/`-` line changed); Qwen got the rebased patch (`_scripts/p11/t2_block.md`).

## Notes for the reviewer

- The literal patches and tests were run in a scratch copy of `dreamnav/` while writing this plan
  (stage HEAD → T1 → T2 → T3): each task's tests are red on the previous stage and green on its own, the
  touched existing tests (`test_ensemble`, `test_no_privileged_access`, `test_planner_regime`,
  `test_phase10_ensemble`, `test_phase09_collision_weight`) stay green, and the mutant lists above are the
  scratch results (T1: 2 equivalent survivors, explained). The full suite was not run in scratch; T1–T3
  acceptance runs it.
- `quorum_rescue` counts tier-found steps even if the risk check then hovers (such a step counts
  `risk_above_threshold` too); F5's rescue rate reads it that way. Rev 2 pins it with a test (A3).
- Rev 2 re-ran the literal T1–T3 tests and patches in a fresh scratch copy (`git archive` of HEAD, WSL venv):
  all three patches apply; rev 1 gave 43 passed; with the rev 2 tests the rev 1 T3 patch fails 2 and the
  rev 2 T3 patch passes 79 across `test_ensemble`, `test_planner_regime`, `test_no_privileged_access`.
- `validity.csv` `step` is the planner's act index in the episode (= env step under `mpc+subgoal`, which
  calls `act` once per step); smoke 4 checks it against `steps.csv`.

## Adversarial review (rev 2, 2026-12-02)

Attacked for: literal-executor safety (could a wrong diff pass the criteria?), T1 byte-identity and NaN
masking, T3 degeneracy, pre-registration order, flight hygiene, port-guard, cold resume. Re-verified in a
scratch copy (`git archive` HEAD + the plan's literal blocks, WSL venv; repo tree untouched) and on the
real phase 10 files (read-only).

Verified, no change: T1's default path is textually the old code (`quorum is None` → two-argument
`_rollout`, AND branch unchanged); the tier runs only when **all** `iterations` of the AND search found
nothing (`best_sequence is None`), as spec §3.2 says; `torch.where` masking makes a quorum-valid score a
mean of finite member scores (a member counted valid had finite forecasts and risks at every step), so
`topk`/elite refit never sees NaN and `-inf` rows are never elites; risk stays the all-member mean (spec
§3.6); the tier starts from the same `self.mean` as the AND search, and a rescue's plan warm-starts the
next AND search. All three patches apply to HEAD; the spec §4 fixtures score as stated through the plan's
`phase11_rules.py` on real data (except the E-c McNemar order, A2).

| # | Sev | Finding | Resolution |
|---|---|---|---|
| A1 | MAJOR | T3 counted a `warm_start` fallback even when the remaining plan was all zeros (rev 1 test: 5 steps, `warm_start` 5 with the 5th flying zeros). So `warm_start_fallbacks` included inert hover steps, and smoke 8's "comparator not inert" check (`> 0`) could not fail: a comparator whose lock entries all start from a zeroed mean (after a risk fallback, a previous exhausted burst, or a goal change) would pass while flying only hover. Design read (task question): the plan's comparator is the user's binding Decision (not §10's tentative "best by mean score"); it does test "does non-hover on fallback break the lock?", but only for a **bounded** burst — ≤ `horizon` steps of the last all-member-accepted plan per AND-accepted step, consumed for good by a risk hover. It does not degenerate at a lock *entry* under AND dynamics (the step before a trailing all-zero run has non-zero `raw_a`, i.e. an accepted plan), so no user question is needed. | Warm-start branch requires `mean[0]` non-zero; zero-plan steps are the plain hover fallback (patch line + Interfaces); test 1 now expects `warm_start` 4; new `test_warm_start_fallback_needs_a_nonzero_plan`; M16/M17. Smoke 8 records movement bought; T8 step 5 counts lock courses with ≥ 1 warm-start step ("comparator inert" if none); F6 printed with the bounded-movement caveat; spec clarification C2. Verified in scratch (rev 1 red, rev 2 green). |
| A2 | MAJOR | Spec §4: "if a known-good fixture does not score as stated, the rule is revised **before Part 20 is committed**", but the real-data fixtures ran only in T11's `--selftest`, after every flight. Also no T4 check touched real `episodes.csv` columns. | T4 acceptance gains `t4_fixtures.py` (literal expected values, run before T7). Scratch run: AND (125,17,8,4109)/(123,20,7,3497)/(135,10,5,3950), F0 20, F1 bad False / good True, F2 good gain 18 removed 20 True, tf-small sum clause False, F3 targets [E-a], E-b closed. Spec §4's E-c pair is (stand-in-only 21, AND-only 12), not "12/21": spec erratum C1. |
| A3 | MAJOR | `quorum_rescue` semantics (found vs flown) were stated only in reviewer notes; no test pinned them, so a literal diff incrementing after the risk check would pass all 7 T1 tests, and F5's "rescue rate" silently counted rescues the risk check hovered. | New T1 test `test_tier_rescue_then_risk_hover_counts_both` (passes on the patch; M5b killed); semantics paragraph in T1 (identity `quorum_rescues + fallbacks_no_valid` = AND-no-valid steps); F5 reports `fallbacks_risk` Ksel − AND beside the rate; Part 20 states it; spec C3. |
| A4 | MAJOR | Byte-identity of the **no-flag ensemble** path at the final code was never checked: goldens are singles, smoke 1 flies `--valid-quorum 3`, smoke 4 `--validity-stats`. Every AND arm (fresh span) flies the no-flag path. | T3 acceptance: no-flag E-a smoke = T0 reference (`t3_noflag.sh`); T7 step 2: `SMOKE=1 ens-a-AND` and `ens-a-D0` via `fly.sh` byte-identical to the reference (also proves the routing); T11 gate repeats it at final HEAD. |
| A5 | MAJOR | T5's `SMOKE=1` flights cannot run in T5: `fly.sh` sources `pred.inc` (exit 6 without `PRED`) and `PRED` exists only after T7. A cold resumer would hit exit 6 and stall. | T5 closes on `DRY`/route/guard checks; smokes and refusal known-bads move to T7 step 2; no T8 launch before it passes. |
| A6 | MAJOR | Ksel routing used `jq` (absent in WSL: `command -v jq` → none), so `--valid-quorum` would get an empty value; and it read `runs/phase11/k0/ksel.json`, a mutable untracked file, so the "frozen" K could change after the freeze commit. | `ksel.py` (`$PY`) reads the run file **and** the committed artifact at the hard-coded KSEL SHA, requires byte-equality and K ∈ {1,2} (known-good + 3 known-bads); `k0_select.py` refuses to overwrite; KSEL row holds both SHAs. |
| A7 | MINOR | The tier / comparator prefix invariant (spec §3.2, Decisions) was checked only on 5 smoke courses; K0, FB and fresh KSEL flights each have a free 150-course AND reference. | `prefix_runs.sh`: FB and K0 vs phase 10 AND (T8, T9), fresh KSEL vs fresh AND (T10); exit 1 → stop and ask. |
| A8 | MINOR | Port-guard gate pointed at `Individual Projects/tools/port-guard.py` without a path; it is under `C:/Users/Palomar/Documents/`, scans only projects registered in its `PORTS.md`, and this repo is not one (no ports opened: grep of `dreamnav/`, `scripts/` for bind/port/localhost is empty). | T11 gate: run the guard by full path (no line from this repo) **plus** a grep of the phase diff for port/bind literals (known-bad fixture given). |
| A9 | MINOR | Drop rule 2 allowed dropping `gru-ens-AND` *or* `gru-ens-KSEL`; one without the other breaks `_names` in F1/F2 and leaves F0's ensemble set unstated. | Pair-only drop; G-E leaves F0/F1/F2 together (F0 floor stays 8); a lone finished G-E flight is F5-only. |
| A10 | MINOR | Cold resume: `<red commit>` SHAs were not recorded anywhere; an interrupted delegation had no recovery order. | `RED` status row; Conventions "Cold resume" gives unpark → status → review-or-re-delegate. |

Not changed: T2's stats (scratch-green; smoke 4's "row steps are all-zero `raw_a` steps" is weak against an
off-by-one inside a lock run, but `row["step"] == 0`/`== 3` unit asserts kill M13); F2's sum clause can
"hold" when Ksel adds timeouts and loses successes equally (negative ΔT) — harmless because the compound is
F1 ∧ F2 and F1 then fails; deadlines (T10 ≈ 95–100 min on the stated order, inside 2 h 45 min).
Question for the user: none required. (Optional, default no: lengthen the comparator's movement beyond one
`horizon` burst per accepted plan — it would no longer be the Decision's definition.)

## Rev 3 (user decision 2026-12-02)

The user changed Q5's comparator from the warm-start burst to **best-by-mean-score** (spec Decisions, "Q5
rev 3"; supersedes the warm-start definition, spec clarification C2 and review finding A1's warm-start
fixes). Changed here: T3 (semantics, Interfaces, 9 literal tests, patch, acceptance, mutants), status row
T3, the FB routing flag (`--fallback-action best-mean`), `check_flight.py`'s column (`best_mean_picks`),
Part 20's set-up sentence, T8 step 5. Choices made for a literal executor and recorded in T3: pool = every
round of the AND search (consistent with the tier's every-round `_search`; no extra draws); risk check as
the T1 rescue (applied to the pick; a hovered pick counts `risk_above_threshold` only); counter = flown picks
(after the risk check, unlike `quorum_rescue`); candidates with an all-zero first action excluded;
`disagreement_weight` ≠ 0 refused. Scratch evidence (T1 + T2 patches applied first): red 9 × `TypeError`;
the rev 2 warm-start code renamed to the new names fails 6 of the 9; the rev 3 patch passes all 48
`tests/test_ensemble.py` tests and the full suite; mutants B1–B9 killed, B10 equivalent.

## Rev 3a (T1 review rulings, 2026-12-02)

T1 smoke 2 (`--valid-quorum 2`) failed the per-episode `prefix_check.py` of T0: episodes 0–1 equal, episode 2
equal up to its first zero row (step 25), episode 3 different at row 0. Cause: `CEMPlanner.generator` is seeded
once per flight (`Controller` → `CEMPlanner(seed=...)`, never per episode), so the tier's extra draws at
episode 2 step 25 shift every later episode. Spec §3.2 promises identity only "up to [the flight's] first
no-valid step", which this is. A separate tier generator would not restore the per-episode form: AND's draws
per step are fixed, but a changed episode has a different length, so the next episode's draws still shift.
Rulings (binding): (1) the tier's risk stays the all-member mean (spec §3.2); `last_predictions` = member 0
under the tier is visualization-only — known minor, recorded in T1's row; (2) the blank line above
`class CEMPlanner` the patch removed is restored; (3) `prefix_check.py` is **flight-level**: per controller,
episodes before the one holding the flight's first all-zero `raw_a` row must be fully equal, that episode
equal up to (excluding) the row, later episodes not compared — applied to smoke 2 (T1), smoke 8 (T3), T5's
`ens-a-FB`/`ens-a-K2` smokes and `prefix_runs.sh` (T8–T10, which now prints the episodes compared per pair);
validated in `_scripts/p11/t1_prefix.sh` (self 0; T1 q2 0; change in an earlier episode 1; change before the
first zero row 1; at the row 0; in a later episode 0 by design); (4) `ast_same.py` gains `Class.method`
names (committed separately).
