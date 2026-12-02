# Phase 09 — pcal fix: keep the collision cut, lose the timeouts: task plan (rev 2)

Spec: `spec.md` rev 2 (`c2757db`), approved by the user 2026-12-01. Branch `yikai-pcal-fix` from local main
`bf69669`. Nothing is pushed; `origin` is never touched. State lives in the status table below; update it in
the same commit that closes a task.

## Status

| Task | What | Owner | Status |
|---|---|---|---|
| T0 | Baseline, `_scripts/p09` set-up, `qwen_run.sh` copy validated, goldens at HEAD | Claude | done 2026-12-02: plan approved by user 2026-12-02; suite 639 passed; qwen_run fake good exit 0 index empty, fake bad exit 5 naming README.md; GRU golden `$G9/gru-B-head` = `$G/gru-B` (bad flip fails: row 0 success); `$G9/pcal-head-a` = `pcal-head-b` (bad flip fails); no phase 08 pcal smoke exists -> deviation: `pcal-head-a` is the spec smoke 3 reference |
| T1 | **Riskiest:** de-duplicated planner Platt (`imagined_logits` keys, `fit_platt` weight, `calibrate --dedupe`); live smoke 1a | tests Claude, code Qwen | done 2026-12-02: red `977c26f` (10 fail: unexpected keyword / unrecognized argument); Qwen diff = block, 3 files, first try (first launch used a relative block path, delegate exit 2, no change); review: no bugs, 2 nits not taken (empty-unique ordering, help wording); mutants 8/9 killed, (3) survives as planned (equivalent); suite 649; smoke 1a: dedupe exit 0, a=0.48973 b=-1.97627 thr=0.24476, weighted_transitions 29535 < 64338 rows, weighted_positives 229 (2282 rows), nan_masked 0 = pcal; plain fit == pcal seed 0 (a, b, all tensors, `compare_ckpt.py`) |
| T2 | Planner-only collision weight (`MPCConfig.collision_weight`, `--collision-weight`); live smoke 2 + golden | tests Claude, code Qwen | done 2026-12-02: red `bdbe3d7` (5 fail: missing attribute / unexpected keyword); Qwen diff = block, 3 files, first try; review: no bugs, risk not taken: `inf` accepted by `not x >= 0` (phase flies only finite grid weights; contract is >= 0), 2 nits; mutants 5/5 killed; test_ensemble (reference) green; suite 654; smoke 2: w20/w5 exit 0, env equal (20.0), mpc collision_weight None vs 5.0, episodes differ; known-bad w20 vs w20 fails; goldens `$G9/pcal-t2` = `pcal-head-a`, `$G9/gru-B-t2` = `$G/gru-B` |
| T3 | `scripts/phase09_rules.py` (R0, W0, P1–P3, descriptive helpers) | tests Claude, code Qwen | done 2026-12-02: red `f049647` (collection error: missing module scripts/phase09_rules.py); Qwen diff = block, 1 file, first try; review agent: 2 bugs taken — `auc` fancy-indexes non-bool labels (uint8 0/1 -> 1.25 vs 0.75), `per_step_table` TypeError on list logits -> Claude test `12425bc` red (1 fail), Qwen re-delegation (block t3b, 3 lines) green first try; risks not taken: NaN logits/slopes/p not rejected (contract silent; inputs finite), numpy-2.0 unique inverse shape (env numpy 2.5.5), 2 nits (unused n, n_trans = row count); mutants 9/9 killed (incl. float-means mutant); suite 669 (654 + 15) |
| T4 | Span 1390000–1390149: smoke, registration, range test | Claude | done 2026-12-02: red `79d71b2` (KeyError: (1390000, 1390149)); span smoke 150/150 generate with a route, known-bad (layout + 1) AssertionError rc 1; register ok, check_ranges rc 0, CRLF holds in both files; suite 670 (669 + 1) |
| T5 | Predictions Part 18 → `PRED` | Claude | done 2026-12-02: `_scripts/p09/add_part18.py` (spec `c2757db` == HEAD spec; §4 body + R0/W0 bullets asserted byte substrings; last Part was 17; CRLF kept), 53 lines; first two runs over-captured the W0 bullet into §3.4 (bullet bound fix), both stashed and dropped before commit; `git diff PRED~1 PRED --stat` = predictions.md only |
| PRED | full SHA of the Part 18 commit | Claude | `2b6c184a63873fa3ab196c0571667adf8d7766e9` |
| T6 | Arm R fits seeds 0–5, `r0.py` (gate R0 + descriptive) | Claude | done 2026-12-02: `fit_r.sh` (guard in `pred.inc`; known-bad fake PRED `cff75cd` (parentless, `git commit-tree` of the empty tree) exit 6, no output dir; hook ignored without `P09_KGB`) six fits rc 0, 12:08–12:10; `r0.py` known-good rc 0 with checks (i) weighted refit == R (a, b) and (ii) unweighted refit == pcal (a, b) to 1e-9 and (iii) at all six seeds; known-bads: pcal passed as R exit 4 (`dedupe=None`), no output; fake PRED exit 6; **R0 holds at all six seeds** (slope_R / slope_pcal 0.269/0.266/0.270/0.263/0.264/0.276) -> arm R stays; seed 0 (a, b) = smoke 1a (0.48973, −1.97627); descriptive: oversampling ratio 4.706 (same data rows every seed: 64338 rows, 0 NaN), b_R − b_pcal −0.78…−0.92 vs −log(ratio) −1.549 (shift about half the naive prior correction); regular-only fit a 0.31–0.35, b −4.16…−4.56 (52310 rows); per-step AUC falls with k (0.98 at k 0 to ~0.89 at k 9). `artifacts/r0.json` |
| T7 | `_scripts/p09/fly.sh`, `check_flight.py`, `fly_batch.sh`; smoke flights (live smoke 1b) | Claude | done 2026-12-02: `fly.sh` (PRED hard-coded, `P09_KGB` hook; DRY prints CW as 6th field), `check_flight.py --cw`, `fly_batch.sh`; `route_check.sh` ROUTING OK 30 names, 3 known-bads exit 8, `tf-small-pcalw-seed0-B` exit 10 (WSEL unset); route known-bad (table row seed4 -> seed3) MISMATCH; check_flight: w5 `--cw 5` OK, w5 bare FAIL (5.0 != None), w20 `--cw 5` FAIL, w20 bare OK; smokes (1950000–1950004) all rc 0 + check_flight OK: **live smoke 1b** `tf-small-pcalr-seed0-B` S/C/T 5/0/0 fallbacks_risk 0 vs `tf-small-pcal-seed0-B` 4/0/1 fallbacks_risk 0; `tf-small-pcalw5-seed0-W0` 5/0/0 (`--cw 5` OK); `gru-B-seed0` OK; refusals: existing output 3, dirty `scripts/` 5, fake PRED 6; scripts copied to `artifacts/` |
| T8 | Stage W0: 9 flights, selection, weight frozen | Claude | done 2026-12-02: `fly_batch.sh w0_names.txt` 12:15–12:33, 9/9 rc 0, all `check_flight.py --cw <w>` OK (`t8_run.sh`); `w0.py` known-bad `--ref-seeds 1,1,2` exit 4, known-good reference 18/3/18 timeouts, 11/4/7 collisions, `mpc_config` equal; totals (seeds 0–2) collisions/timeouts: w10 39/10, w5 70/2, w2.5 83/2 vs pcal (w20) 22/39, limit 33 → **no weight qualifies, `selected` None → arm W dropped**: six `tf-small-pcalw-seed*-B` names removed from `t9_names.txt` (21 left), `WSEL` stays unset (route_check exit-10 line stays valid). Collisions rise steeply as w falls; timeouts nearly vanish. `artifacts/w0.json`, `artifacts/w0.py` |
| T9 | Confirmatory flights on 1390000–1390149 (≤ 27) | Claude | done 2026-12-02: 21 names (arm W dropped) launched 12:34, deadline 15:04, BATCH DONE 13:44, 21/21 rc 0, nothing skipped or aborted; `t9_check.sh` (known-good W0 names fail=0; known-bads: smoke dir with other layouts rc 1, flipped success rate mismatch rc 1): all `check_flight.py` OK, one sorted layout list, summary rates match; S/C/T sums tf-small 633/261/6, pcal 722/67/111, pcalr 711/170/19, gru-B (3 seeds) 404/44/2 (per flight in `results.md` §3) |
| T10 | `score9.py`, `results.md`, Part 18 outcomes, final gates, live smokes 3–4 | Claude | done 2026-12-02: `score9.py --selftest` 15/15; mutants 5/5 killed (P1 on 5 seeds, margin 8, P3 pro-X significance, P4 rows reversed, P4 held on not-worse); **live smoke 4** fake PRED exit 6, nothing written. Outcomes arm R: P1 held (19 vs 111), P2 failed (170 > 100.5), P3 failed (seed 1 44/10 against R), P4 failed (no difference shown, 13.0 < 16), P5 no difference shown (gap −16.2, 8 against / 2 for); fixes false. `results.md`, `artifacts/score.json`, Part 18 outcomes (+17 lines, CRLF kept). Gates: suite 670 passed; **live smoke 3** `$G9/pcal-final` equals `pcal-head-a` (5 ep / 1288 steps), `$G9/gru-B-final` equals `$G/gru-B` (5 / 471); `git diff bf69669 -- dreamnav/` only spec §5 symbols + the two `cli._main` hunks, `evaluate.py` untouched; port-guard 3 findings, none here (cs336, philosophical-practice); status clean except `?? .claude/`. Deviation: P5 scored with `cross_pairings` per this plan (spec wording "rule v1"). Scripts in `artifacts/` |

## Order and drop rule

T0 → T1 → T2 → T3 → T4 → T5 → T6 → T7 → T8 → T9 → T10.

- T1 is riskiest: if the de-duplicated fit is wrong, arm R (the primary arm) is wrong. Its live smoke runs
  the real `calibrate --dedupe` in the task.
- T5 (`PRED`) is committed before T6 (any R fit), T8 (W0 flights) and T9. `fly.sh`, `r0.py` and `score9.py`
  refuse (exit 6) unless `git merge-base --is-ancestor $PRED HEAD`.
- **Smoke-id exemption.** Flights on 1950000–1950004 (`--layout-offset 950000`) and calibrations written to
  `/tmp` are not evidence and may run before `PRED` (as phase 08).
- **Gate drops (not at a deadline).** R0 fails at any seed → arm R dropped entirely (spec §3.2): its six
  names are removed from the T9 list, recorded. W0 selects nothing → arm W dropped: its six names removed.
- **Deadline drop (T9 only).** Deadline = T9 launch + 2 h 30 min, written into the T9 row at launch. If
  `gru-B-seed[0-2]` (the last three names) have not started, they go into `_scripts/p09/skip.txt`; P5 is then
  reported "not flown". Nothing else is droppable; if `tf-small`, `tf-small-pcal` and every surviving arm
  are not all flown at the deadline, the phase stops and asks. A running flight is never killed.

## Conventions (every task)

- **Scripts.** As phase 08 "Conventions" with `p09` for `p08`. Files in
  `C:\Users\Palomar\Desktop\RL&OC\Project\_scripts\p09\`, run as
  `MSYS_NO_PATHCONV=1 wsl -e bash -c "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09/<name>.sh' <args>"`.
  Python goes in script files, never inline. Every shell script starts with `source
  "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09/header.inc"` = phase 08 `header.inc` plus:
  ```bash
  G9=~/dreamnav-golden/p09; R9=runs/phase09; S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09'
  S8='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08'; R8=runs/phase08; R8W=runs/phase08/world
  ```
- **Tests are Claude's; code is Qwen's.** Claude writes the literal tests below, runs them, records the red
  line (missing attribute / unexpected keyword / missing module — not a fixture error; a fixture-plumbing
  error is fixed by Claude without touching any assertion and recorded) and commits red
  (`Add failing <x> tests`). Qwen writes the code (`Add <x>`). Claude never weakens an assertion to pass a
  diff. One-line commit messages, no trailers.
- **Delegation.** Only through `bash _scripts/p09/qwen_run.sh <block.md>` (Git Bash). No torch in the
  sandbox: no `verify:` lines. Qwen edits only the files its block names. After every delegation
  `git status --porcelain` lists only those files plus `?? .claude/`.
- **Parking.** `data/planned-ranges.json` is parked by `qwen_run.sh` in `~/p09-parked`. `runs/**`, `data/**`
  bulk are git-ignored. Goldens in `~/dreamnav-golden/p07`, `p08`, `p09`.
- **Review and known-bads.** After each accepted diff a **separate** adversarial-review agent attacks it
  before the gates. Claude then runs the task's known-bads in a scratch copy `/tmp/p09-<task>` (never the
  shared tree); every mutant must be killed, a survivor gets a test before the task closes.
- **No `--split test`.** Evidence span 1390000–1390149 is flown only by `_scripts/p09/fly.sh` in T9; W0 span
  1370000–1370074 only in T8.
- **`PRED` is hard-coded** in every p09 script (`fly.sh`, `fit_r.sh`, `r0.py`, `score9.py`); unlike phase 08
  it is not overridable from `PRED=`. The known-bad uses a separate hook `P09_FAKE_PRED=<sha>`, honoured only
  when `P09_KGB=1` is also set, and it may only make the check stricter (replace PRED with the fake SHA).
- **Every guard** (`fly.sh` refusals and routing, `check_flight.py`, `r0.py` checks, `score9.py`) is
  validated on a known-good and a known-bad; both results go in the status row.
- **Long runs** (T6 fits, T8, T9) are detached: `nohup setsid bash <script> <args> > ~/p09-logs/<name>.out 2>&1 &`.
- **Cold resume.** Every output is committed or written to a path named in its task; a task finding its
  output already present reads its status row instead of rerunning. A flight directory without
  `summary.json` is aborted: move it to `$R9/aborted/<NAME>-<timestamp>`, refly, record under Deviations.
- **Checkpoint paths.** Uncalibrated sources: `$TF6/tf-small/seed{0,1,2}/world.pt`,
  `$R8W/tf-small/seed{3,4,5}/world.pt`. pcal: `$R7/world/tf-small-pcal/seed{0,1,2}/world-pcal.pt`,
  `$R8W/tf-small-pcal/seed{3,4,5}/world-pcal.pt`. Arm R (new): `$R9/world/tf-small-pcalr/seed{0-5}/world-pcalr.pt`.
  Teacher-calibrated `tf-small`: `$TF6/tf-small/seed{0,1,2}/world-cal.pt`, `$R8W/tf-small/seed{3,4,5}/world-cal.pt`.
  GRU: `$L5/seed{0,1,2}/world-cal.pt`.

---

## T0 — baseline and set-up (Claude)

1. `git status` clean except `?? .claude/`; HEAD is the plan commit on `yikai-pcal-fix`.
2. `_scripts/p09/header.inc` (above), `pytest.sh` (as p08).
3. Copy `_scripts/p08/qwen_run.sh` → `_scripts/p09/qwen_run.sh`, every `p08-parked` → `p09-parked`. Validate
   with the p08 fake delegates (`QWEN_RUN_DELEGATE`): known-good exit 0, empty index; known-bad exit 5 naming
   the file. Afterwards status shows only `?? .claude/`.
4. Full suite count (expected 639; another number is recorded, not fixed).
5. Goldens at HEAD (no other flight running): GRU `bash $S7/golden_fly.sh $G9/gru-B-head` equals `$G/gru-B`
   (`compare_golden.py`); pcal golden `_scripts/p09/golden_pcal.sh <out>` = `$S8/golden_tfs.sh` with
   `--world $R7/world/tf-small-pcal/seed0/world-pcal.pt`, flown to `$G9/pcal-head-a` and `$G9/pcal-head-b`;
   the two are equal (reference for T2 and T10). Known-bad: `$S8/flip_success.py` copy fails the compare.
   Spec §7 smoke 3 names "the phase 08 smoke": if `/tmp/p08-smoke/tf-small-pcal-seed0-B` or a phase 08 pcal
   seed-0 smoke still exists, compare `pcal-head-a` with it and record; if none exists (phase 08 smoked seed 3
   only, in `/tmp`), record the deviation: the HEAD golden at `bf69669`-equivalent code replaces it.

Acceptance: all recorded in the status row; no commit except the row.

## T1 — de-duplicated planner Platt (tests Claude, code Qwen) — riskiest

### Interfaces

```python
# dreamnav/planner_regime.py
def imagined_logits(model, episodes, mode="subgoal", env_config=None, keys=False):
    """keys False: (torch float32 [N], numpy bool [N]) exactly as before.
    keys True: (logits, labels, keys) with keys numpy int64 [N, 4], one row per logit, columns
    (episode index in `episodes`, absolute transition index record["t"] + k, anchor record["t"],
    1 if record["regular"] else 0), k = 0 .. len(record["logits"]) - 1, same order as the logits."""

# dreamnav/calibrate.py
def fit_platt(logits, labels, weight=None):
    """weight None: the existing code path, untouched (no weight passed to the loss).
    Otherwise weight is array-like [N]; ValueError containing "weight" unless shape == labels.shape and
    every entry is finite and > 0. w = weight / weight.mean() (float64) and the loss is
    F.binary_cross_entropy_with_logits(params[0] * z + params[1], y, weight=w)."""

def calibrate(world, data, output, uncalibrated_threshold=None, regime="teacher", dedupe=False):
    """dedupe True and regime != "planner" -> ValueError("dedupe needs regime 'planner'; the teacher regime
    has one row per transition."), raised right after the regime check (no file written).
    dedupe True: logits, labels, keys = imagined_logits(..., keys=True); the NaN mask is applied to all
    three; then for each surviving row, multiplicity = number of surviving rows with the same
    (keys[:, 0], keys[:, 1]); weight = 1 / multiplicity; a, b = fit_platt(logits, labels, weight=weight).
    The calibration record additionally holds "dedupe": True, "weighted_positives": float(sum of weight
    over label-1 rows), "weighted_transitions": float(sum of weight). "transitions", "positives",
    "nll_before", "nll_after" stay row-level and unweighted.
    dedupe False: imagined_logits is called exactly as today (no keys argument) and the record gains no key."""
```

CLI (`dreamnav/cli.py`, calibrate subparser): `calibrate.add_argument("--dedupe", action="store_true",
help="Planner regime: weight each real transition once (1 / number of anchors that contain it)")`.
Dispatch: `--world` → `calibrate_world(args.world, args.data, args.output, regime=args.regime,
dedupe=args.dedupe)`; `--ensemble` with `--dedupe` → `ValueError("--dedupe applies to --world only, not to
--ensemble.")` (checked before the existing `--regime` check).

### Tests (literal; Claude commits these red): `tests/test_phase09_dedupe.py`

```python
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import dreamnav.calibrate as cal
from dreamnav import planner_regime as pr
from dreamnav.calibrate import calibrate, fit_platt

ROOT = Path(__file__).parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fx = load("tpr9", "tests/test_planner_regime.py")
cr = load("tcr9", "tests/test_calibrate_regime.py")


def test_imagined_logits_keys():
    model = fx.tf()
    eps = [fx.episode(), fx.episode((25, 30), seed=4)]
    plain = pr.imagined_logits(model, eps, "subgoal", fx.CFG)
    assert len(plain) == 2 and len(pr.imagined_logits(model, eps, "subgoal", fx.CFG, keys=False)) == 2
    logits, labels, keys = pr.imagined_logits(model, eps, "subgoal", fx.CFG, keys=True)
    np.testing.assert_allclose(logits.numpy(), plain[0].numpy(), atol=1e-6)
    np.testing.assert_array_equal(labels, plain[1])
    expected = [(i, r["t"] + k, r["t"], int(r["regular"]))
                for i, ep in enumerate(eps) for r in pr.replay(model, ep, "subgoal", 1., 0., fx.CFG)
                for k in range(len(r["logits"]))]
    assert keys.dtype == np.int64 and keys.shape == (len(labels), 4)
    assert [tuple(row) for row in keys.tolist()] == expected
    assert any(row[3] == 0 for row in expected) and any(row[3] == 1 for row in expected)
    for (i, transition, _, _), label in zip(expected, labels):
        assert label == bool(eps[i]["collisions"][transition])


def test_fit_platt_weight_none_is_unchanged_and_ones_match():
    z, y = cr.overlapping(400)
    assert fit_platt(z, y) == fit_platt(z, y, weight=None)
    np.testing.assert_allclose(fit_platt(z, y, weight=np.ones(400)), fit_platt(z, y), atol=1e-9)


def test_fit_platt_integer_weights_equal_duplicated_rows():
    z, y = cr.overlapping(300, seed=1)
    w = np.random.default_rng(2).integers(1, 4, size=300)
    dz, dy = torch.as_tensor(np.repeat(z.numpy(), w)), np.repeat(y, w)
    np.testing.assert_allclose(fit_platt(z, y, weight=w), fit_platt(dz, dy), atol=1e-6)
    np.testing.assert_allclose(fit_platt(z, y, weight=7.0 * w), fit_platt(z, y, weight=w), atol=1e-9)
    assert not np.allclose(fit_platt(z, y, weight=w), fit_platt(z, y), atol=1e-4)


@pytest.mark.parametrize("bad", [np.ones(49), np.r_[np.ones(49), 0.], np.r_[np.ones(49), -1.], np.r_[np.ones(49), np.nan]])
def test_fit_platt_weight_refusals(bad):
    z, y = cr.overlapping(50)
    with pytest.raises(ValueError, match="weight"):
        fit_platt(z, y, weight=bad)


def crafted():
    """200 rows: rows 2j, 2j+1 (j < 50) share transition (0, j); rows 100.. are unique (1, row - 100),
    reusing episode 0's transition numbers; the anchor column differs from the transition column.
    Row 3 is NaN, so transition (0, 1) survives once."""
    z, y = cr.overlapping(200, seed=5)
    y = y.copy()
    y[1:100:2] = y[0:100:2]
    y[0], y[1] = True, True                       # a shared positive transition
    z = z.clone()
    z[3] = float("nan")
    keys = np.zeros((200, 4), dtype=np.int64)
    keys[:100, 0], keys[:100, 1] = 0, np.arange(100) // 2
    keys[100:, 0], keys[100:, 1] = 1, np.arange(100)
    keys[:, 2], keys[:, 3] = keys[:, 1] - (np.arange(200) % 2), 1
    return z, y, keys


def test_calibrate_dedupe_weights_after_the_mask(tmp_path, monkeypatch):
    z, y, keys = crafted()
    calls = []

    def fake(model, episodes, mode="subgoal", env_config=None, keys=False):
        calls.append(keys)
        return (z, y, crafted()[2]) if keys else (z, y)

    monkeypatch.setattr(cal, "imagined_logits", fake)
    w = cr.world(tmp_path)
    data = cr.ev.write_val(tmp_path / "d", cr.EPISODES(), fx.LAYOUT)
    result = calibrate(w, data, tmp_path / "r.pt", regime="planner", dedupe=True)
    keep = ~torch.isnan(z).numpy()
    mult = np.ones(200)
    mult[:100] = 2.0
    mult[2] = 1.0                                   # its partner row 3 was masked
    weight = (1.0 / mult)[keep]
    a, b = fit_platt(z[torch.as_tensor(keep)], y[keep], weight=weight)
    assert (result["collision_a"], result["collision_b"]) == (a, b)
    record = torch.load(tmp_path / "r.pt", weights_only=True)["calibration"]
    assert record["dedupe"] is True and record["regime"] == "planner" and record["nan_masked"] == 1
    assert record["weighted_transitions"] == pytest.approx(150.0)
    assert record["weighted_positives"] == pytest.approx(float(weight[y[keep]].sum()))
    assert record["transitions"] == 199 and record["positives"] == int(y[keep].sum())
    plain = calibrate(w, data, tmp_path / "p.pt", regime="planner")
    assert calls == [True, False]
    assert not {"dedupe", "weighted_positives", "weighted_transitions"} & set(
        torch.load(tmp_path / "p.pt", weights_only=True)["calibration"])
    assert (plain["collision_a"], plain["collision_b"]) == fit_platt(z[torch.as_tensor(keep)], y[keep])


def test_dedupe_needs_the_planner_regime(tmp_path):
    w = cr.world(tmp_path)
    data = cr.ev.write_val(tmp_path / "d", cr.EPISODES(), fx.LAYOUT)
    with pytest.raises(ValueError, match="dedupe needs regime 'planner'"):
        calibrate(w, data, tmp_path / "t.pt", dedupe=True)
    assert not (tmp_path / "t.pt").exists()


def test_cli_dedupe(tmp_path):
    w = cr.world(tmp_path)
    data = cr.ev.write_val(tmp_path / "d", cr.EPISODES(), fx.LAYOUT)
    base = [sys.executable, "-m", "dreamnav", "calibrate", "--data", str(data)]
    run = subprocess.run(base + ["--world", str(w), "--regime", "planner", "--dedupe", "--output", str(tmp_path / "c.pt")],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode in (0, 2), run.stderr[-2000:]
    if run.returncode == 0:
        assert torch.load(tmp_path / "c.pt", weights_only=True)["calibration"]["dedupe"] is True
    else:
        assert "not positive" in run.stderr + run.stdout
    bad = subprocess.run(base + ["--ensemble", str(w), str(w), "--dedupe", "--output", str(tmp_path / "e.pt")],
                         capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode == 2 and "--dedupe applies to --world only" in bad.stderr
    teacher = subprocess.run(base + ["--world", str(w), "--dedupe", "--output", str(tmp_path / "t.pt")],
                             capture_output=True, text=True, cwd=ROOT)
    assert teacher.returncode == 2 and "dedupe needs regime 'planner'" in teacher.stderr
    assert not (tmp_path / "e.pt").exists() and not (tmp_path / "t.pt").exists()
```

Note for the reviewer of the test (not Qwen): `weighted_transitions` = 150 because 49 shared pairs + the
lone survivor (0, 1) + 100 unique = 150 transitions, each of total weight 1.

### Delegation block (to Qwen)

Files: `dreamnav/planner_regime.py` (`imagined_logits` only), `dreamnav/calibrate.py` (`fit_platt`,
`calibrate` only), `dreamnav/cli.py` (the calibrate subparser and its dispatch only). The Interfaces block
verbatim, plus these literals:
- In `imagined_logits`, build `keys` with `np.asarray(rows, dtype=np.int64).reshape(-1, 4)`; when
  `keys=False` the function body must produce exactly the old `return torch.cat(logits), np.concatenate(labels)`.
- Multiplicity: `_, inverse, counts = np.unique(keys[:, :2], axis=0, return_inverse=True, return_counts=True);
  weight = 1.0 / counts[inverse.reshape(-1)]` on the masked keys.
- `fit_platt` with `weight is None` must not pass `weight=` to the loss (byte-identical to today).
- Do not touch `tests/`, `scripts/`, any other function.

### Acceptance

- The 10 new tests pass (6 functions, the refusal test parametrised 4 ways); full suite = T0 + 10; `git diff -- dreamnav/` shows only the three named functions
  and the calibrate subparser/dispatch.
- Existing `tests/test_calibrate*.py`, `tests/test_planner_regime*.py` unchanged and green.
- **Live smoke 1a (real data, in this task):** `_scripts/p09/t1_smoke.sh` runs
  `$PY -m dreamnav calibrate --world $TF6/tf-small/seed0/world.pt --data $VALC --regime planner --dedupe
  --output ~/p09-smoke/t1/seed0-pcalr.pt`: exit 0; printed `collision_b` < −1.130 (pcal seed 0's b); record
  `dedupe` True, `weighted_transitions` < `transitions`, `nan_masked` equals pcal seed 0's record; and the
  same command without `--dedupe` to `~/p09-smoke/t1/seed0-pcal.pt` reproduces pcal seed 0's (a, b) exactly
  (`collision_a`, `collision_b` compared with `==`; `$S7/compare_ckpt.py` for the tensors). Both recorded in the row.

### Known-bads (Claude, `/tmp/p09-t1`)

(1) keys column 1 = `record["t"]` (anchor, not t+k); (2) multiplicity computed before the NaN mask;
(3) weight passed raw, not normalised (normalisation does not move the optimum, so this mutant is
expected to survive: record it as equivalent, not a gap); (4) `fit_platt` ignores weight;
(5) `regular` column always 1; (6) dedupe silently accepted for the teacher regime; (7) `weighted_positives`
counted in rows; (8) multiplicity grouped by `(keys[:, 0], keys[:, 2])` (anchor); (9) multiplicity grouped by
`keys[:, 1]` alone (episode ignored). Each except (3) must fail a test.

## T2 — planner-only collision weight (tests Claude, code Qwen)

### Interfaces

```python
# dreamnav/config.py
@dataclass
class MPCConfig:
    ...                                   # existing fields unchanged, in order
    risk_threshold: float = 0.85
    collision_weight: float | None = None # None -> the EnvConfig's collision_weight

    def __post_init__(self):
        <existing check unchanged>
        if self.collision_weight is not None and not self.collision_weight >= 0:
            raise ValueError("collision_weight must be None or >= 0.")
```

- `dreamnav/planner.py` `CEMPlanner._member_rollout`: before the loop,
  `collision_weight = cfg.collision_weight if self.config.collision_weight is None else self.config.collision_weight`;
  in `reward`, `cfg.collision_weight * risk` becomes `collision_weight * risk`. Nothing else changes
  (survival, goal bonus, fallback, `act`).
- `dreamnav/cli.py` `planner_args`: `parser.add_argument("--collision-weight", type=float, default=None)`;
  the shared `mpc = MPCConfig(...)` line adds `collision_weight=args.collision_weight`.
- `evaluate.py` unchanged; `summary.json` `mpc_config` gains `"collision_weight"` via `asdict`.

### Tests (literal; Claude commits these red): `tests/test_phase09_collision_weight.py`

```python
import importlib.util
import inspect
import math
import sys
from pathlib import Path

import pytest
import torch

import dreamnav.cli
import dreamnav.evaluate
from dreamnav.config import EnvConfig, MPCConfig
from dreamnav.evaluate import Controller
from dreamnav.planner import CEMPlanner

ROOT = Path(__file__).parents[1]
_s = importlib.util.spec_from_file_location("te9", ROOT / "tests/test_ensemble.py")
te = importlib.util.module_from_spec(_s)
_s.loader.exec_module(te)


def test_default_and_refusals():
    assert MPCConfig().collision_weight is None and MPCConfig(collision_weight=0.0).collision_weight == 0.0
    for bad in (-1.0, math.nan):
        with pytest.raises(ValueError, match="collision_weight"):
            MPCConfig(collision_weight=bad)


def test_planner_weight_equals_env_weight_in_the_penalty_only():
    torch.set_num_threads(1)
    a = CEMPlanner(te.make_model(7), EnvConfig(), MPCConfig(collision_weight=5.0, **te.SMALL), seed=3)
    b = CEMPlanner(te.make_model(7), EnvConfig(collision_weight=5.0), MPCConfig(**te.SMALL), seed=3)
    te.same(te.fly(a), te.fly(b))
    c = CEMPlanner(te.make_model(7), EnvConfig(), MPCConfig(**te.SMALL), seed=3)
    d = CEMPlanner(te.make_model(7), EnvConfig(), MPCConfig(collision_weight=20.0, **te.SMALL), seed=3)
    te.same(te.fly(c), te.fly(d))


def test_the_weight_changes_the_score_monotonically():
    torch.set_num_threads(1)
    obs = torch.as_tensor(te.observation(0), dtype=torch.float32)
    actions = torch.rand(16, 4, 4, generator=torch.Generator().manual_seed(0)) * 2 - 1
    scores, risks = {}, {}
    for w in (None, 5.0, 0.0):
        p = CEMPlanner(te.make_model(7), EnvConfig(), MPCConfig(collision_weight=w, **te.SMALL), seed=3)
        score, _, _, risk = p._member_rollout(p.model, None, 1.0, 0.0, obs, actions, 16, 4)
        scores[w], risks[w] = score, torch.stack(risk)
    assert torch.equal(risks[None], risks[5.0]) and torch.equal(risks[5.0], risks[0.0])
    assert not torch.allclose(scores[None], scores[5.0]) and not torch.allclose(scores[5.0], scores[0.0])
    assert (scores[0.0] >= scores[5.0]).all() and (scores[5.0] >= scores[None]).all()
    # survival unchanged -> the score is linear in the weight: (20 - 5) = 3 * (5 - 0)
    assert torch.allclose(3 * (scores[0.0] - scores[5.0]), scores[5.0] - scores[None], atol=1e-5)


def test_the_callers_env_config_is_not_mutated():
    torch.set_num_threads(1)
    env = EnvConfig()
    te.fly(CEMPlanner(te.make_model(7), env, MPCConfig(collision_weight=5.0, **te.SMALL), seed=3))
    assert env == EnvConfig()


def test_cli_hands_the_weight_to_the_controller(tmp_path, monkeypatch):
    calls = []

    def recorder(*args, **kwargs):
        calls.append(inspect.signature(Controller).bind(*args, **kwargs).arguments)
        raise ValueError("recorded")

    monkeypatch.setattr(dreamnav.evaluate, "Controller", recorder)
    base = ["dreamnav", "demo", "--controller", "mpc", "--world", "a.pt", "--output", str(tmp_path / "demo")]
    for extra in (["--collision-weight", "5"], []):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            dreamnav.cli.main()
    assert [call["mpc_config"].collision_weight for call in calls] == [5.0, None]
```

### Delegation block (to Qwen)

Files: `dreamnav/config.py` (`MPCConfig` only), `dreamnav/planner.py` (`_member_rollout` only),
`dreamnav/cli.py` (`planner_args` and the one `mpc = MPCConfig(...)` line only). The Interfaces block
verbatim. The new field goes **after** `risk_threshold` (positional order of existing fields unchanged).
`tests/reference_planner.py` is not touched.

### Acceptance

- 5 new tests pass; full suite = T1 + 5; existing
  `test_one_member_is_bit_identical_to_the_reference` green (the reference stays equivalent at default).
- **Live smoke 2 (in this task):** `_scripts/p09/t2_smoke.sh` flies pcal seed 0 with `mpc+subgoal` on
  `--layout-offset 950000 --episodes 5` twice, to `~/p09-smoke/t2/w20` (no new flag) and `~/p09-smoke/t2/w5`
  (`--collision-weight 5`); `_scripts/p09/t2_check.py` asserts `summary["env_config"]` equal in both with
  `collision_weight == 20.0`, `summary["mpc_config"]["collision_weight"]` `None` vs `5.0`, and `manifest`
  (if present) env fields equal. Known-bad: the check run on `w20` vs `w20` must fail (weights equal).
- **Golden (live smoke 3 early):** `golden_pcal.sh $G9/pcal-t2` equals `$G9/pcal-head-a`; `golden_fly.sh
  $G9/gru-B-t2` equals `$G/gru-B`.

### Known-bads (Claude, `/tmp/p09-t2`)

(1) weight also multiplies survival; (2) override applied only when > 0 (so 0.0 ignored); (3) `--collision-weight`
parsed but not passed to `MPCConfig`; (4) `__post_init__` uses `< 0` (NaN accepted); (5) override read from
`EnvConfig` mutated in place. Each must fail a test.

## T3 — `scripts/phase09_rules.py` (tests Claude, code Qwen)

### Interfaces

```python
# scripts/phase09_rules.py — pure numpy / fractions, no torch, no file I/O, no main
import numpy as np
from fractions import Fraction

def multiplicity(keys) -> np.ndarray           # int64 [N]: rows sharing (keys[:,0], keys[:,1])
def oversampling_ratio(keys, labels) -> float  # (pos rows / pos transitions) / (neg rows / neg transitions)
def slope_median(logits, labels, a, b) -> float
def r0_gate(slope_r, slope_pcal) -> bool
def auc(logits, labels) -> float | None
def per_step_table(logits, labels, keys) -> list[dict]
def w0_select(results, pcal) -> float | None
def p1(x_timeouts, pcal_timeouts) -> dict
def p2(x_collisions, tf_collisions, pcal_collisions) -> dict
def p3(rows, x_failures, pcal_failures) -> dict
def fixes(p1_result, p2_result, p3_result) -> bool
```

- `oversampling_ratio`: ValueError containing "label" if a transition carries both labels, ValueError
  containing "class" if either class is absent.
- `slope_median`: `p = 1 / (1 + exp(-(a*z + b)))` in float64; `np.median(a * p * (1 - p))` over label-0 rows;
  ValueError if there are none.
- `r0_gate`: ValueError if `slope_pcal <= 0`; True iff `3 * slope_r <= slope_pcal`.
- `auc`: Mann–Whitney with average ranks for ties; `None` if either class is absent.
- `per_step_table`: k = keys[:,1] − keys[:,2]; one dict per distinct k ascending:
  `{"k": int, "n": int, "positives": int, "auc": auc(...)}`.
- `w0_select(results, pcal)`: `results = {weight: {"collisions": int, "timeouts": int}}` (totals over seeds),
  `pcal = {"collisions": int, "timeouts": int}`. Qualify iff `2 * collisions <= 3 * pcal["collisions"]`;
  return the qualifying weight with the fewest timeouts, ties → the larger weight; none → None.
- `p1`: both lists length 6 else ValueError. `testable = sum(t >= 10 for t in pcal) >= 3`. Not testable →
  `{"testable": False, "held": None, ...}`. Else `held = 2 * sum(x) <= sum(pcal) and sum(t <= 5 for t in x) >= 5`.
  Returns `{"testable", "held", "x_total", "pcal_total", "x_at_most_5"}`.
- `p2`: lengths 6. `below_tf = sum(x < t)`; `held = below_tf >= 5 and 2 * sum(x) <= 3 * sum(pcal)`. Returns
  `{"below_tf", "x_total", "pcal_total", "held"}`.
- `p3`: `rows` = per-seed `{"pcal_only": int, "x_only": int, "p": float}`, lengths of all three equal and ≥ 1.
  `against = sum(r["p"] < 0.05 and r["pcal_only"] > r["x_only"])`; `held = against == 0 and
  sum(x_failures) <= sum(pcal_failures) + 5 * n`. Returns `{"against", "x_mean", "pcal_mean", "held"}`
  (means as floats).
- `fixes`: `p1_result["held"] is True and p2_result["held"] and p3_result["held"]`.

### Tests (literal; Claude commits these red): `tests/test_phase09_rules.py`

```python
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = load("phase09_rules")


def k(pairs):
    return np.array([[e, t, t, 1] for e, t in pairs], dtype=np.int64)


def test_multiplicity():
    keys = np.array([[0, 5, 5, 1], [0, 5, 0, 1], [0, 6, 5, 1], [1, 5, 5, 1]], dtype=np.int64)
    assert R.multiplicity(keys).tolist() == [2, 2, 1, 1]


def test_oversampling_ratio():
    keys = k([(0, 1), (0, 2), (0, 2), (0, 9), (0, 9), (0, 9), (0, 9), (1, 9), (1, 9)])
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=bool)
    assert R.oversampling_ratio(keys, labels) == pytest.approx(2.0)      # (6/2) / (3/2)
    with pytest.raises(ValueError, match="label"):
        R.oversampling_ratio(k([(0, 1), (0, 1), (0, 2)]), np.array([0, 1, 1], dtype=bool))
    with pytest.raises(ValueError, match="class"):
        R.oversampling_ratio(k([(0, 1), (0, 2)]), np.array([0, 0], dtype=bool))


def test_slope_median():
    s = 1 / (1 + np.exp(-20.0))
    got = R.slope_median(np.array([0.0, 10.0, 0.0]), np.array([0, 0, 1], dtype=bool), 2.0, 0.0)
    assert got == pytest.approx(np.median([2 * 0.25, 2 * s * (1 - s)]))
    assert R.slope_median(np.array([0.0, 5.0]), np.array([0, 1], dtype=bool), 1.0, -1.0) == pytest.approx(
        np.exp(-1) / (1 + np.exp(-1)) ** 2)
    with pytest.raises(ValueError):
        R.slope_median(np.array([1.0]), np.array([1], dtype=bool), 1.0, 0.0)


def test_r0_gate():
    assert R.r0_gate(1.0, 3.0) is True and R.r0_gate(1.0000001, 3.0) is False and R.r0_gate(0.0, 1e-9) is True
    with pytest.raises(ValueError):
        R.r0_gate(0.1, 0.0)


def test_auc_and_per_step_table():
    assert R.auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1], dtype=bool)) == pytest.approx(0.75)
    assert R.auc(np.array([0.5, 0.5]), np.array([0, 1], dtype=bool)) == pytest.approx(0.5)
    assert R.auc(np.array([0.5, 0.7]), np.array([0, 0], dtype=bool)) is None
    keys = np.array([[0, 10, 10, 1], [0, 11, 10, 1], [0, 12, 11, 0], [0, 12, 10, 1], [1, 4, 4, 1]], dtype=np.int64)
    logits = np.array([0.1, 0.9, 0.2, 0.3, 0.6])
    labels = np.array([0, 1, 1, 1, 1], dtype=bool)
    assert R.per_step_table(logits, labels, keys) == [
        {"k": 0, "n": 2, "positives": 1, "auc": pytest.approx(1.0)},
        {"k": 1, "n": 2, "positives": 2, "auc": None},
        {"k": 2, "n": 1, "positives": 1, "auc": None}]


def test_w0_select():
    pcal = {"collisions": 30, "timeouts": 39}
    assert R.w0_select({10: {"collisions": 30, "timeouts": 20}, 5: {"collisions": 40, "timeouts": 5},
                        2.5: {"collisions": 60, "timeouts": 1}}, pcal) == 5
    assert R.w0_select({10: {"collisions": 30, "timeouts": 5}, 5: {"collisions": 40, "timeouts": 5}}, pcal) == 10
    assert R.w0_select({2.5: {"collisions": 45, "timeouts": 9}}, pcal) == 2.5
    assert R.w0_select({2.5: {"collisions": 46, "timeouts": 0}, 5: {"collisions": 90, "timeouts": 0}}, pcal) is None


PCAL_T = [26, 5, 35, 3, 3, 17]          # sum 89


@pytest.mark.parametrize("x, held", [([2, 1, 3, 0, 0, 6], True), ([6, 6, 1, 1, 1, 1], False),
                                     ([0, 0, 0, 0, 0, 44], True), ([0, 0, 0, 0, 0, 45], False)])
def test_p1(x, held):
    got = R.p1(x, PCAL_T)
    assert got["testable"] is True and got["held"] is held and got["pcal_total"] == 89


def test_p1_not_testable_and_length():
    got = R.p1([0] * 6, [26, 5, 9, 3, 3, 17])
    assert got["testable"] is False and got["held"] is None
    with pytest.raises(ValueError):
        R.p1([0] * 5, [26, 5, 35, 3, 3])


def test_p2():
    tf, pcal = [73, 101, 33, 14, 8, 27], [23, 9, 18, 5, 4, 4]                 # pcal sum 63
    assert R.p2([10, 5, 9, 2, 3, 4], tf, pcal)["held"] is True
    assert R.p2([73, 101, 9, 2, 3, 4], tf, pcal)["below_tf"] == 4
    assert R.p2([73, 101, 9, 2, 3, 4], tf, pcal)["held"] is False
    assert R.p2([73, 5, 9, 2, 3, 0], tf, pcal)["held"] is True               # exactly 5 below; 2 * 92 <= 189
    assert R.p2([29, 30, 30, 4, 1, 0], tf, pcal)["held"] is True             # 2 * 94 = 188 <= 189
    assert R.p2([30, 30, 30, 4, 1, 0], tf, pcal)["held"] is False            # 2 * 95 = 190 > 189


def test_p3():
    ok = [{"pcal_only": 5, "x_only": 5, "p": 1.0}] * 6
    assert R.p3(ok, [10] * 6, [10] * 6)["held"] is True
    assert R.p3(ok, [15] * 6, [10] * 6)["held"] is True                       # sum 90 <= 60 + 30
    assert R.p3(ok, [15, 15, 15, 15, 15, 16], [10] * 6)["held"] is False
    against = ok[:5] + [{"pcal_only": 20, "x_only": 5, "p": 0.01}]
    assert R.p3(against, [10] * 6, [10] * 6)["against"] == 1 and R.p3(against, [10] * 6, [10] * 6)["held"] is False
    edge = ok[:5] + [{"pcal_only": 20, "x_only": 5, "p": 0.05}]
    assert R.p3(edge, [10] * 6, [10] * 6)["held"] is True
    favour = ok[:5] + [{"pcal_only": 5, "x_only": 20, "p": 0.01}]
    assert R.p3(favour, [10] * 6, [10] * 6)["held"] is True
    three = [{"pcal_only": 5, "x_only": 5, "p": 1.0}] * 3
    assert R.p3(three, [8, 8, 7], [3, 3, 2])["held"] is True                  # 23 <= 8 + 15 exactly; floats say no
    with pytest.raises(ValueError):
        R.p3(ok[:5], [10] * 6, [10] * 6)


def test_fixes():
    yes = {"held": True}
    assert R.fixes(yes, yes, yes) is True
    assert R.fixes({"held": None}, yes, yes) is False and R.fixes(yes, {"held": False}, yes) is False
```

### Delegation block, acceptance, known-bads

Block: the Interfaces section verbatim; only `scripts/phase09_rules.py` is written. Acceptance: all tests
pass; full suite = T2 + the new count. Known-bads in `/tmp/p09-t3`: `3*r <= p` → `3*r < p`; `>= 5` → `> 5`
in p1/p2; ties → smaller weight; `p <= 0.05`; `pcal_only > x_only` dropped from `against`; k = keys[:,1];
auc ties as 0; float means compared (`sum/n`). Each must fail a test.

## T4 — span 1390000–1390149 (Claude)

1. **Red test** `tests/test_phase09_ranges.py` = phase 08's with `(1390000, 1390149)` and name
   `"phase 09 pcal-fix courses"`; red `KeyError: (1390000, 1390149)` recorded.
2. **Span smoke:** `_scripts/p09/span_smoke.py` (p08's with 1390000–1390150) prints `150/150 generate with a
   route`; known-bad (`layout + 1`) fails.
3. **Registration** `_scripts/p09/register_ranges.py` (p08's pattern; CRLF; each anchor once):
   `planned-ranges.json` appends the row after the 1380000 row; `seed-ranges.md` adds
   `| 1390000–1390149 | val | challenge | phase 09 pcal-fix courses |` after the 1380000 row and the sentence
   "1390000–1390149 (val, challenge) are the phase 09 courses: flown in arm B by the GRU, `tf-small`,
   `tf-small-pcal`, `tf-small-pcalr` and `tf-small-pcalw`, never logged to `data/`." after the phase 08 one.
   `check_ranges.py data --retired data/flights` exit 0; CRLF holds; suite = T3 + 1. Commit `Register phase 09 courses`.

## T5 — predictions Part 18 (Claude)

`_scripts/p09/add_part18.py` appends `## Part 18 — pcal fix (committed <date>, before any arm R fit, W0
flight or evidence flight)`: a set-up paragraph (span, command `--layout-offset 390000 --episodes 150`, every
arm's checkpoint path from Conventions, W0 span/weights/rule, drop rules, spec SHA `c2757db`) then spec §4
**verbatim** (checked as a byte substring of the spec), plus R0 and W0 rules from spec §3.2/§3.3. Asserts the
last `## Part` is 17 and "Part 18" absent; keeps CRLF. Commit `Register predictions for phase 09`; full SHA →
**`PRED`** row; written into `fly.sh`, `r0.py`, `score9.py`. Acceptance: `git diff PRED~1 PRED --stat` only
`predictions.md`.

## T6 — arm R fits and gate R0 (Claude)

1. `_scripts/p09/fit_r.sh` (detached; six fits, two at a time; first line after the header
   `git merge-base --is-ancestor $PRED HEAD || { echo "predictions not committed; refusing"; exit 6; }`,
   known-bad: the parentless fixture SHA via the test hook below → exit 6, no output dir created): for s in 0–5,
   `$PY -m dreamnav calibrate --world <uncalibrated s> --data $VALC --regime planner --dedupe --output
   $R9/world/tf-small-pcalr/seed$s/world-pcalr.pt`, stdout to `$R9/world/tf-small-pcalr/seed$s/calibrate.log`.
2. `_scripts/p09/r0.py` (refuses without `PRED`, exit 6) per seed: loads the uncalibrated model and the
   episodes as `calibrate` does (`_read_validation_data`), `imagined_logits(..., keys=True)`, NaN mask;
   **checks** — (i) refitting `fit_platt(z, y, weight=1/multiplicity)` reproduces the R checkpoint's (a, b)
   to 1e-9, (ii) refitting unweighted reproduces pcal's (a, b) to 1e-9 (same data as pcal), (iii) R record
   has `dedupe` True and `regime` planner; then computes with `phase09_rules`: slope medians R / pcal, R0,
   `oversampling_ratio`, b_R − b_pcal vs −log(ratio), regular-only unweighted fit (rows with keys[:,3] == 1),
   `per_step_table`. Writes `$R9/r0.json`; copied to `docs/phases/09-pcal-fix/artifacts/r0.json`.
3. Known-good / known-bad: known-bad = `r0.py` run with the pcal checkpoint passed as R → check (iii) fails
   and exits nonzero; a parentless fake `PRED` → exit 6.
4. **Decision** in the row: R0 holds at all six seeds → arm R stays; any seed fails → arm R dropped (spec
   §3.2), the six `tf-small-pcalr` names removed from T9's list, recorded.

## T7 — flight scripts and smokes (Claude)

`_scripts/p09/fly.sh` = p08's with: `PRED` = T5 SHA; `OFFSET=390000`, `OUT=$R9/$NAME`, logs `~/p09-logs`;
`EXTRA=""` appended to the evaluate line; cases kept: `gru-B-seed[012]` (only B), `tf-small-seed[0-5]-B`,
`tf-small-pcal-seed[0-5]-B`; new:
- `tf-small-pcalr-seed[0-5]-B`: `CKPT=$R9/world/tf-small-pcalr/seed$s/world-pcalr.pt`.
- `tf-small-pcalw-seed[0-5]-B`: pcal checkpoint of seed s, `EXTRA="--collision-weight $WSEL"`; `WSEL` is a
  literal set in T8's commit; while it is empty the name exits 10 (`weight not selected`).
- `tf-small-pcalw<w>-seed[012]-W0` with `w ∈ {10, 5, 2.5}` (any other w → exit 8): pcal seed s,
  `EXTRA="--collision-weight <w>"`, `OFFSET=370000; EPISODES=75; OUT=$R9/w0/$NAME`.
Latency gate as p08 (`tf-small` gate for every `tf-small*` name). `route_check.sh` checks every name against a
literal table, and exits 8 for `tf-small-pcalw7-seed0-W0`, `tf-small-pcalr-seed6-B`, `gru-A-seed0`.

`_scripts/p09/check_flight.py` = p08's plus `--cw <w>`: asserts `summary["mpc_config"]["collision_weight"] ==
float(w)`; without `--cw` asserts it is `None` (so a W flight cannot pass as a non-W one). Known-good / bad:
the T2 smoke dirs (`~/p09-smoke/t2/w5` with `--cw 5` passes, without fails; `~/p09-smoke/t2/w20` with `--cw 5` fails).
`fly_batch.sh` = p08's reading `t9_names.txt` / `skip.txt`.

Smokes (`SMOKE=1`, 1950000–1950004): `tf-small-pcalr-seed0-B` (**live smoke 1b**: rc 0, `check_flight`
OK, `fallbacks_risk` total reported vs `tf-small-pcal-seed0-B` smoke), `tf-small-pcalw5-seed0-W0`
(check with `--cw 5`), `tf-small-pcal-seed0-B`, `gru-B-seed0`. Refusals as p08 (existing output 3, dirty
`scripts/` 5, fake `PRED` 6). Scripts copied to `docs/phases/09-pcal-fix/artifacts/`.

## T8 — stage W0 (Claude)

1. `fly_batch.sh w0_names.txt` (9 names, four at a time). All pass `check_flight.py <dir> 1370000 75
   mpc+subgoal <pcal ckpt> --cw <w>`.
2. `_scripts/p09/w0.py`: totals of collisions and timeouts over seeds 0–2 per w (timeouts = rows neither
   success nor collision, as `score8.count`); pcal reference from `runs/phase07/tf-small-pcal-seed{0,1,2}-B`
   episodes.csv (timeouts must equal 18/3/18 and collisions 11/4/7 — checked, so the 1.5× limit is 33; each
   phase 07 `summary.json` `mpc_config` must equal today's `asdict(MPCConfig())` minus `collision_weight`;
   a mismatch stops); `w0_select`. Known-bad: the reference read from seed 1 twice → the check stops. Writes
   `$R9/w0/w0.json` and the artifact copy.
3. Selected w → set `WSEL=<w>` in `fly.sh`, commit `Freeze phase 09 W0 weight`; None → arm W dropped, its six
   names removed, recorded.

## T9 — confirmatory flights (Claude)

`t9_names.txt` in this order: `tf-small-seed0..5-B`, `tf-small-pcal-seed0..5-B`, `tf-small-pcalr-seed0..5-B`
(if R kept), `tf-small-pcalw-seed0..5-B` (if W kept), `gru-B-seed0..2`. Launch time and deadline into the row.
Live smoke 7-style check: every flight passes `check_flight.py` (with `--cw $WSEL` for W), all `episodes.csv`
share one sorted layout list, summary rates match episode counts. S/C/T recorded per flight.

## T10 — score, results, gates (Claude)

1. `_scripts/p09/score9.py` (modelled on `score8.py`; refuses without `PRED`, exit 6 — **live smoke 4**):
   per surviving arm X: P1 `p1(X timeouts, pcal timeouts)`; P2 `p2(X coll, tf-small coll, pcal coll)`;
   P3 `p3(rows X vs pcal from success maps with mcnemar_exact, X failures, pcal failures)`; P4
   `phase08_rules.rule_v2(tf-small successes, X successes, rows)` verdict == "improvement"; P5
   `cross_pairings(gru-B, X)` verdict (descriptive); `fixes`. `--selftest` on fixture dicts (known-good and
   known-bad for each P); mutants (P1 on 5 seeds, margin 8, P3 counting pro-X significance) killed.
2. `results.md`, `artifacts/score.json`, Part 18 outcomes appended (CRLF kept).
3. Gates: full suite green (count recorded); `golden_pcal.sh $G9/pcal-final` equals `$G9/pcal-head-a` and
   `golden_fly.sh $G9/gru-B-final` equals `$G/gru-B` (**live smoke 3**); `git diff bf69669 -- dreamnav/`
   only the symbols in spec §5 plus, in `cli._main`, the calibrate dispatch and the shared `mpc = MPCConfig(...)`
   line (both expected; spec §5's "calibrate args" / "planner_args" understated them — recorded); port-guard clean for this project; status clean except `?? .claude/`.

## Time

T0–T5 ≈ 3 h (two Qwen tasks with review); T6 ≈ 25 min fits + 10 min `r0.py`; T7 ≈ 40 min; T8 ≈ 35 min (9
flights, four at a time); T9 ≈ 2 h; T10 ≈ 1 h.

## Review fold (rev 2)

Adversarial plan review of rev 1 (`a732320`), 11 findings, no blockers, all accepted: (1) `crafted()` keys
made discriminating (episode 1 reuses transition numbers, anchor ≠ transition), mutants 8–9 added; (2) T2
linearity assertion (kills survival leaks) and a no-mutation test for the caller's `EnvConfig`; (3) test
counts corrected (T1 10, T2 5 after the new test); (4) p2 exactly-5 case and an n = 3 exact-mean p3 witness;
(5) `cli._main` hunks named in the diff-scope gate; (6) `fit_r.sh` `PRED` guard; (7) smoke outputs moved
from `/tmp` to `~/p09-smoke`; (8) `PRED` hard-coded, separate known-bad hook; (9) `compare_ckpt.py` is in
`$S7`; (10) spec smoke 3 reference handled in T0; (11) W0 reference guard pins collisions and `mpc_config`,
with a known-bad.

## Deviations / takeovers

- T0: spec §7 smoke 3 "phase 08 smoke" reference does not exist (phase 08 smoked seed 3 in `/tmp`, gone); `$G9/pcal-head-a` (HEAD = `bf69669` code) replaces it.
