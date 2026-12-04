# Phase 13 plan: frozen-GRU training speed (salvage of phase 12) — rev 2, 2026-12-04

Spec: `docs/phases/13-frozen-gru-speed/spec.md` rev 2, approved 2026-12-04 (ce48961).
Branch `yikai-frozen-gru-speed`. Never push origin; the fork push is asked at merge.

## Status (update this table first after every step; it is the resume point)

| Task | What | Owner | Status |
|---|---|---|---|
| T1 | `scripts/phase13_select.py` pure rules (select, near_best, course_se, arm means, paired compare, P8–P10) | Qwen, review + mutants Claude | done (killed 8/8) |
| T2 | `scripts/phase13_score.py selection` (C-curve loader + selection builder); run on real C data; must equal spec §3.3 | Qwen, run Claude | done (matches §3.3) |
| T3 | Part 22 predictions + `selection.json` + phase 12 spec note, one commit; `_scripts/p13/PRED` | Claude | done (PRED 3b839f0) |
| T4 | p13 tooling: `fly13.sh`, `fly13_batch.sh`, `span_gate.py`; known-good/bad; live smokes §6.1–6.2 | Claude | done (validation 15/15; smokes §6.1 3/3 rc0 + foo rc8, §6.2 rc6/rc0) |
| T5 | `scripts/phase13_score.py score` (fresh loader, table, paired compares, P8–P10) + fixture tests | Qwen, review Claude | done (killed 3/3 + 1 equivalent, see Deviations) |
| T6 | `scripts/phase13_d1.py` distance fns (Qwen) + driver (Claude); run → `runs/phase13/d1.json` | Qwen + Claude | done: 6 pass, mutants 4/4 killed; known-good held/fit maha 7.36/7.78 (5%), bad noisy 29.8 (4.0x); peak RSS 4.8 GB, GPU 0.12 GB; reading B-wm weakened (final>sel 3/3, rho +0.06/+0.23/-0.18), P-wm weakened |
| T7 | Span gate; fresh flights: 9 finals + gru-B + gru-A | Claude | done: span gate clean (runs+data 297 files; WSL home dirs 12); batch rc 0, 11/11 check_flight OK (re-checked independently); gp psim .97/.96/.99, pwm .51/.61/.73, bwm .13/.12/.13, gru-B .94, gru-A .38 |
| T8 | Re-hash pinned tooling; `score12.py`; commit `score12.json` copy | Claude | done: 5/5 pinned hashes equal spec §2; score12 rc 0, no REFUSED; selection recomputed from curves.csv = selection.json 9/9 |
| T9 | 7 `-sel` fresh flights | Claude | done: batch rc 0, 7/7 check_flight OK (re-checked); gp bwm-sel .82/.84/.82, psim-s0-sel .98, pwm-sel .50/.68/.70 |
| T10 | `phase13_score.py score` on real outputs → `runs/phase13/score13.json` (+ total accounting); live smoke §6.4 | Claude | done: §6.4 rc 0, no REFUSED; overhead total 6430.0 s (gru 1529.0 + data train 4026.5 + val 874.6; calibration null); P8 holds (−0.017), P9 holds (gru-B − bwm-sel S +0.178, se .038), P10 holds (C .109 ≥ .033); curves13 = 111 study points + 6 smoke (c/s0) |
| T11 | Figures (≤ 5) + `results.md` with Deviations | Claude | done: fig1–5 (S13/figures.py, WSL), results.md (P0–P10, both accountings, Amendment A, D1 per d1_notes, env return, Deviations) |
| T12 | Close-out: gates, goldens, Part 21/22 outcomes, phase 12 plan rows, merge to local main, memory | Claude | done: 833 passed, ruff 195, goldens gru-B + ppo SAME vs p12 (SB3 2.9.2, gym 1.4.0, torch 2.15.0+cu132), outcomes e74faee, merged |

## Order and drop rule
- Riskiest first: T1–T2 decide whether the pre-fixed selection table reproduces. **Any mismatch in T2 stops the
  phase for the user.**
- All repo code (T1, T2, T5, T6 functions) lands before the first fresh flight (T7). Reason: `qwen_run.sh` parks
  `runs/` and `data/`, which would break running flights, and `fly.sh`'s `refuse_dirty` refuses a dirty
  `dreamnav/` or `scripts/`. **No delegation while any flight runs.**
- Pre-committed drop order if time runs short (presentation 2026-12-11): (1) the `gru-A` flight, (2) figure 5
  (throughput/update share), (3) D1's overlay on figure 4 (`d1.json` and its `results.md` line stay). Nothing
  else is droppable; T3 before T7 and T8 before T9 are never reordered.

## Conventions
- `REPO` = `C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project`; `S12` = `../_scripts/p12/`,
  `S13` = `../_scripts/p13/` (neither is under git; S13 is new and Claude-written). WSL path of S13:
  `/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p13/`.
- WSL scripts source `$S12/header.inc` (gives `$PY`, `PYTHONPATH=.`, cd into REPO, `$R12`, `$GRU`, `$DC`, `$ST`,
  parking guard exit 7) and, for flight helpers, `$S12/t9.inc` (`refuse_busy`, `refuse_dirty`, `need`, `absent`,
  `read_task`). From Bash: `MSYS_NO_PATHCONV=1 wsl -e bash "/mnt/c/.../_scripts/p13/x.sh" args`.
- Tests: `bash $S12/pytest.sh [paths]` (WSL venv; Windows python has no torch). Green = 0 failed and passed =
  808 + new tests. Test files load scripts with `importlib.util.spec_from_file_location`, as
  `tests/test_phase12_rules.py` does.
- Ruff: Windows `C:\Users\Palomar\.local\bin\ruff`. New files print "All checks passed!";
  `ruff check dreamnav tests scripts --statistics` total ≤ 195. Literal test code below is pre-checked with
  `--config "lint.isort.known-first-party=['dreamnav']" --stdin-filename` before it is written to the tree.
- Delegation (spec/CLAUDE.md): Claude writes the red test into the tree (uncommitted), `S13/t<n>_block.md`
  (Goal, Interfaces, notes and acceptance copied verbatim from this plan, the red test path, "Touch only:
  <files>", "Do not edit tests/, docs/, data/, runs/"), `S13/t<n>.sha` = `sha256sum` of the red test file(s), then
  `bash $S12/qwen_run.sh S13/t<n>_block.md S13/t<n>.sha` (run_in_background; it parks `data/` and `runs/` and
  restores on exit). If `qwen.ps1 status` is DOWN, start `C:/llama.cpp/llama-server.exe` with the `qwen.ps1 Up`
  args. Review = read the full `git diff` + `sha256sum -c` of the red tests; the delegate's report is not
  authoritative. A wrong diff is re-delegated once with a tighter block; a second failure is taken over by Claude
  and listed under Deviations.
- Mutants run on a copy under WSL `/tmp/p13-mut/` (`cp -r scripts tests` into it, run pytest there with
  `PYTHONPATH`), never in the shared tree. Record "killed k/k" in Status.
- Commits: one per task, the exact one-line message given in the task, no trailer.
- Cold resume: Status table + the task's **Resume** line. Long runs write their output dir and refuse to
  overwrite (exit 3).

---

## T1 — `scripts/phase13_select.py` pure rules (Qwen)

**Goal.** Stdlib-only module holding every rule the selection and the P8–P10 verdicts use, so Part 22 (T3) can
cite tested functions.

**Interfaces** (exact; later tasks use only these names):
```python
INF = float("inf")
def label_key(ckpt: str) -> float          # "ckpt-t015" -> 15.0, "ckpt-final" -> INF; anything else ValueError
def in_curve(ckpt: str) -> bool            # True iff ckpt matches ^ckpt-t\d{3}$ or == "ckpt-final"
def course_se(gps: list[float]) -> float   # statistics.stdev(gps) / sqrt(len(gps)); len < 2 -> ValueError
def select_checkpoint(curve: list[dict]) -> dict
    # points have keys "ckpt", "wall_seconds", "gp" (others ignored); points with not in_curve(ckpt) are dropped;
    # returns the point minimising (-gp, wall_seconds, label_key(ckpt)); ValueError if no in-curve point
def near_best(curve: list[dict], se: float) -> dict
    # threshold = round(max in-curve gp - se, 9); in-curve points sorted by (wall_seconds, label_key(ckpt));
    # returns the first with gp >= threshold
def arm_course_means(flights: dict[str, dict[int, float]]) -> dict[int, float]
    # flights: run name -> {layout_id: value}; ValueError if the runs' layout_id sets differ or flights is empty;
    # returns {layout_id: mean over runs}
def paired_compare(a: dict[int, float], b: dict[int, float]) -> dict
    # ValueError if a.keys() != b.keys() or fewer than 2 courses; d = a - b per course (sorted layout_id);
    # returns {"n", "mean": round(mean d, 9), "se": round(course_se(d), 9), "wins": #d>0, "losses": #d<0, "ties": #d==0}
def p8(pairs: list[tuple[float, float]]) -> dict
    # pairs = (fresh_gp, c_gp) per seed; value = round(statistics.median(f - c), 9);
    # {"value": value, "verdict": "holds" if value >= -0.10 else "falsified"}
def p9(gru_b: dict[int, float], bwm_sel: dict[int, float]) -> dict
    # c = paired_compare(gru_b, bwm_sel); {**c, "verdict": "holds" if c["mean"] > 0 else "falsified"}
def p10(bwm_sel: dict[int, float], psim_sel: dict[int, float]) -> dict
    # bwm = round(mean of bwm_sel values, 9), psim likewise; {"bwm", "psim", "verdict": "holds" if bwm >= psim else "falsified"}
```

**Red test** `tests/test_phase13_select.py` (literal):
```python
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("phase13_select", Path(__file__).parents[1] / "scripts/phase13_select.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)


def pt(ckpt, wall, gp):
    return {"ckpt": ckpt, "wall_seconds": wall, "gp": gp}


def test_label_key_and_in_curve():
    assert sel.label_key("ckpt-t015") == 15.0 and sel.label_key("ckpt-final") == float("inf")
    with pytest.raises(ValueError):
        sel.label_key("ckpt-n0200000")
    assert sel.in_curve("ckpt-t001") and sel.in_curve("ckpt-final")
    assert not sel.in_curve("ckpt-n0200000") and not sel.in_curve("ckpt-t01")


def test_select_max_gp():
    curve = [pt("ckpt-t001", 10, 0.2), pt("ckpt-t003", 30, 0.9), pt("ckpt-final", 99, 0.5)]
    assert sel.select_checkpoint(curve)["ckpt"] == "ckpt-t003"


def test_select_tie_smallest_wall_then_label():
    curve = [pt("ckpt-t007", 50, 0.8), pt("ckpt-t005", 40, 0.8), pt("ckpt-t002", 60, 0.8)]
    assert sel.select_checkpoint(curve)["ckpt"] == "ckpt-t005"
    same_wall = [pt("ckpt-t010", 40, 0.8), pt("ckpt-t003", 40, 0.8), pt("ckpt-final", 40, 0.8)]
    assert sel.select_checkpoint(same_wall)["ckpt"] == "ckpt-t003"


def test_select_excludes_n_checkpoints_and_final_can_win():
    curve = [pt("ckpt-n2000000", 1, 0.99), pt("ckpt-t010", 50, 0.7), pt("ckpt-final", 90, 0.8)]
    assert sel.select_checkpoint(curve)["ckpt"] == "ckpt-final"
    with pytest.raises(ValueError):
        sel.select_checkpoint([pt("ckpt-n0200000", 1, 0.5)])


def test_course_se():
    assert sel.course_se([0.0, 1.0, 0.0, 1.0]) == pytest.approx(0.5773502691896258 / 2)
    with pytest.raises(ValueError):
        sel.course_se([0.3])
    with pytest.raises(ValueError):
        sel.paired_compare({1: 1.0}, {1: 0.0})
    with pytest.raises(ValueError):
        sel.arm_course_means({})


def test_near_best_plateau_and_inclusive_boundary():
    curve = [pt("ckpt-t001", 100, 0.5), pt("ckpt-t002", 200, 0.80), pt("ckpt-t003", 300, 0.84),
             pt("ckpt-t005", 400, 0.85), pt("ckpt-final", 500, 0.83), pt("ckpt-n0200000", 50, 0.99)]
    assert sel.near_best(curve, 0.02)["ckpt"] == "ckpt-t003"
    assert sel.near_best(curve, 0.05)["ckpt"] == "ckpt-t002"
    assert sel.near_best(curve, 0.0)["ckpt"] == "ckpt-t005"


def test_arm_course_means_uses_all_seeds():
    got = sel.arm_course_means({"a-s0": {1: 1.0, 2: 0.0}, "a-s1": {1: 0.0, 2: 0.0}, "a-s2": {1: 1.0, 2: 1.0}})
    assert got == {1: pytest.approx(2 / 3), 2: pytest.approx(1 / 3)}
    with pytest.raises(ValueError):
        sel.arm_course_means({"a-s0": {1: 1.0}, "a-s1": {2: 1.0}})


def test_paired_compare_hand_fixture():
    a = {1: 1.0, 2: 1.0, 3: 0.0, 4: 0.5}
    b = {1: 0.0, 2: 1.0, 3: 1.0, 4: 0.0}
    got = sel.paired_compare(a, b)
    assert (got["n"], got["wins"], got["losses"], got["ties"]) == (4, 2, 1, 1)
    assert got["mean"] == pytest.approx(0.125)
    assert got["se"] == pytest.approx(round(sel.course_se([1.0, 0.0, -1.0, 0.5]), 9))
    with pytest.raises(ValueError):
        sel.paired_compare({1: 1.0, 2: 0.0}, {1: 1.0, 3: 0.0})


def test_p8_boundary():
    assert sel.p8([(0.7, 0.8), (0.9, 0.8), (0.0, 0.9)]) == {"value": -0.1, "verdict": "holds"}
    assert sel.p8([(0.6999, 0.8), (0.9, 0.8), (0.0, 0.9)])["verdict"] == "falsified"


def test_p9_strict():
    assert sel.p9({1: 1.0, 2: 0.0}, {1: 0.0, 2: 1.0})["verdict"] == "falsified"
    assert sel.p9({1: 1.0, 2: 1.0}, {1: 0.0, 2: 1.0})["verdict"] == "holds"


def test_p10_direction_and_equality():
    assert sel.p10({1: 1.0, 2: 0.0}, {1: 0.0, 2: 1.0})["verdict"] == "holds"
    assert sel.p10({1: 0.4, 2: 0.4}, {1: 0.6, 2: 0.6})["verdict"] == "falsified"
    assert sel.p10({1: 0.8, 2: 0.6}, {1: 0.6, 2: 0.6}) == {"bwm": 0.7, "psim": 0.6, "verdict": "holds"}
```
Touch only: `scripts/phase13_select.py`.

**Acceptance.** (a) `sha256sum -c S13/t1.sha` passes (test unchanged); (b) `bash $S12/pytest.sh
tests/test_phase13_select.py` → 11 passed; (c) ruff clean on the new file; (d) module imports stdlib only
(`grep -E '^(import|from)' scripts/phase13_select.py` shows only math/statistics/re); (e) Claude's mutants, each
red: argmax→argmin; tie-break picks the last tied point; `ckpt-n*` included; `arm_course_means` returns the first
seed's values; P8 `>=`→`>`; P9 `>`→`>=`; P10 `>=`→`<=`; `near_best` `>=`→`>`. Killed 8/8 recorded.
**Commit** `Phase 13 T1: phase13_select rules (selection, near-best, paired compare, P8-P10)`.
**Resume.** If the test file exists but the module does not, re-run the delegation; if both exist, go to review.

---

## T2 — `scripts/phase13_score.py selection` and the real selection table (Qwen, then Claude)

**Goal.** Load every run's C curve from `runs/phase12/` and build the selection table with T1's functions.

**Interfaces:**
```python
RUN_RE = r"^(psim|pwm|bwm)-s[012]$"
def load_c_curves(r12: Path) -> dict[str, list[dict]]
    # for every r12/"c"/<run>/<ckpt>/goal_progress.json with re.match(RUN_RE, run): read it; it must hold exactly
    # one controller (else ValueError); read r12/"train"/<run>/<ckpt>/"training.json" (missing -> FileNotFoundError);
    # point = {"run", "ckpt", "wall_seconds": training["wall_seconds"], "gp": g["mean_gp"],
    #          "se": sel.course_se(g["gp"]), "n": g["episodes"]}; every ckpt kept (ckpt-n* included);
    # each run's list sorted by (wall_seconds, ckpt)
def build_selection(curves: dict[str, list[dict]]) -> dict
    # {"rule": RULE, "runs": {run: {"ckpt", "c_gp", "wall_seconds", "se",
    #   "fresh_flight": None if ckpt == "ckpt-final" else f"fresh/{run}-sel",
    #   "near_best": {"ckpt", "c_gp", "wall_seconds"}}}}  (runs in sorted order)
    # chosen = sel.select_checkpoint(points); se = chosen["se"]; nb = sel.near_best(points, se)
RULE = "max C gp over ckpt-t* + ckpt-final; ties: smallest wall_seconds, then smallest grid label (spec 13 §3.3)"
def main(argv=None) -> int   # argparse subcommand "selection": --r12 (default runs/phase12), --out (required);
                             # exit 3 with "REFUSED(3): <out> exists" if --out exists; out.parent.mkdir(parents=True,
                             # exist_ok=True); writes JSON indent=1, returns 0
```
`sel` is loaded inside `phase13_score.py` with `spec_from_file_location` from `Path(__file__).parent /
"phase13_select.py"`. T5 adds a `score` subcommand to the same `main`.

**Red test** `tests/test_phase13_score.py` (literal; T5 appends to it):
```python
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("phase13_score", Path(__file__).parents[1] / "scripts/phase13_score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def put_c(r12, run, ckpt, wall, gps, controllers=("ppo",)):
    d = r12 / "c" / run / ckpt
    d.mkdir(parents=True)
    body = {c: {"mean_gp": sum(gps) / len(gps), "episodes": len(gps), "gp": gps, "layout_ids": list(range(len(gps)))}
            for c in controllers}
    (d / "goal_progress.json").write_text(json.dumps(body))
    t = r12 / "train" / run / ckpt
    t.mkdir(parents=True)
    (t / "training.json").write_text(json.dumps({"wall_seconds": wall}))


@pytest.fixture
def r12(tmp_path):
    put_c(tmp_path, "bwm-s0", "ckpt-t001", 10.0, [0.2, 0.4])
    put_c(tmp_path, "bwm-s0", "ckpt-t002", 20.0, [0.8, 0.9])
    put_c(tmp_path, "bwm-s0", "ckpt-t003", 30.0, [0.8, 1.0])
    put_c(tmp_path, "bwm-s0", "ckpt-final", 90.0, [0.0, 0.2])
    put_c(tmp_path, "psim-s1", "ckpt-n0200000", 5.0, [1.0, 1.0])
    put_c(tmp_path, "psim-s1", "ckpt-t002", 20.0, [0.6, 0.8])
    put_c(tmp_path, "psim-s1", "ckpt-final", 80.0, [0.8, 1.0])
    put_c(tmp_path, "s0", "ckpt-final", 1.0, [1.0, 1.0])
    return tmp_path


def test_load_c_curves(r12):
    curves = score.load_c_curves(r12)
    assert sorted(curves) == ["bwm-s0", "psim-s1"]
    assert [p["ckpt"] for p in curves["psim-s1"]] == ["ckpt-n0200000", "ckpt-t002", "ckpt-final"]
    p = curves["bwm-s0"][2]
    assert (p["ckpt"], p["wall_seconds"], p["n"]) == ("ckpt-t003", 30.0, 2)
    assert p["gp"] == pytest.approx(0.9) and p["se"] == pytest.approx(0.1)


def test_load_refuses_two_controllers(tmp_path):
    put_c(tmp_path, "pwm-s2", "ckpt-final", 1.0, [0.5, 0.5], controllers=("ppo", "mpc"))
    with pytest.raises(ValueError):
        score.load_c_curves(tmp_path)


def test_build_selection(r12):
    got = score.build_selection(score.load_c_curves(r12))
    b = got["runs"]["bwm-s0"]
    assert (b["ckpt"], b["fresh_flight"], b["wall_seconds"]) == ("ckpt-t003", "fresh/bwm-s0-sel", 30.0)
    assert b["c_gp"] == pytest.approx(0.9)
    assert (b["near_best"]["ckpt"], b["near_best"]["wall_seconds"]) == ("ckpt-t002", 20.0)
    p = got["runs"]["psim-s1"]
    assert (p["ckpt"], p["fresh_flight"]) == ("ckpt-final", None)
    assert p["near_best"]["ckpt"] == "ckpt-final"
    assert got["rule"] == score.RULE


def test_selection_cli_refuses_overwrite(r12, tmp_path):
    out = tmp_path / "sel.json"
    assert score.main(["selection", "--r12", str(r12), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["runs"]["bwm-s0"]["ckpt"] == "ckpt-t003"
    assert score.main(["selection", "--r12", str(r12), "--out", str(out)]) == 3
```
(Hand check: psim-s1's in-curve max is final 0.9 with se 0.1, threshold 0.8; t002 is 0.7, so near-best is
final. bwm-s0: max t003 0.9, se 0.1, threshold round(0.9 − 0.1, 9) = 0.8; by wall t001 is 0.3, t002 is 0.85, so
near-best is t002 (which a `nb = chosen` shortcut fails). `c/s0` is ignored by
`RUN_RE`; `ckpt-n0200000` is loaded but never selected.)

Touch only: `scripts/phase13_score.py`.

**Acceptance (Qwen part).** sha check; 4 new tests pass + T1's 11 still pass; ruff clean; diff reviewed.
**Claude part — real table.**
1. In WSL: `$PY scripts/phase13_score.py selection --r12 runs/phase12 --out runs/phase13/selection.json`.
2. Compare to spec §3.3 by a one-line python check: the `ckpt` per run must equal psim-s0 t015, psim-s1 final,
   psim-s2 final, pwm-s0 t010, pwm-s1 t007, pwm-s2 t010, bwm-s0 t003, bwm-s1 t010, bwm-s2 t003, and the quoted
   C gp (psim-s0 0.989, bwm-s0 0.806, bwm-s1 0.877, bwm-s2 0.833) must match to 3 decimals. Exactly 7
   non-null `fresh_flight`s.
3. **Any mismatch: STOP, report to the user, do not continue.**
4. Cross-check against an independent path: count of points per run equals the C flight dirs listed in
   `S12/t16_list.txt` for that run.
**Commit** `Phase 13 T2: phase13_score selection subcommand (C curve loader)`.
**Resume.** If `runs/phase13/selection.json` exists, go to step 2.

---

## T3 — Part 22 + selection.json + phase 12 spec note (Claude; the pre-registration commit)

1. `cp runs/phase13/selection.json docs/phases/13-frozen-gru-speed/selection.json` (byte-identical; `cmp`).
2. Append to `docs/phases/04-data-and-world-model/predictions.md` (**CRLF**; write with a stdlib script
   `S13/add_part22.py` that opens in binary, asserts the file ends with `\r\n` and has no bare `\n`, appends,
   and re-asserts): heading `## Part 22 — frozen-GRU training speed, phase 13 salvage (committed 2026-12-0x,
   before any fresh flight)`, then P8, P9, P10 verbatim from spec §4, the Amendment A rule verbatim from §3.3,
   the P7 reporting rule from §3.2, and the line "Verdicts are computed by `scripts/phase13_select.py::p8/p9/p10`
   (T1 commit <sha>) on `docs/phases/13-frozen-gru-speed/selection.json`."
3. Prepend to `docs/phases/12-dream-speed/spec.md` (keep its line endings; check with `file`): a dated note
   "> 2026-12-04: the "SuperMimic-style" label for B-wm is withdrawn; B-wm is BPTT through the frozen GRU with no
   model refit. The measurement continues in phase 13 (`docs/phases/13-frozen-gru-speed/spec.md`). The text
   below is the unchanged pre-registration record."
4. Commit `Phase 13 T3: Part 22 predictions and checkpoint selection, before fresh flights`.
5. `git rev-parse HEAD > ../_scripts/p13/PRED`.

**Acceptance.** `git show --stat HEAD` lists exactly those three files plus `selection.json` (Status-table updates
to this plan go in their own `Phase 13: plan status` commits, never in this one); `git diff HEAD~1 -- predictions.md` shows
only appended lines; CRLF check passes; `S13/PRED` = HEAD.
**Resume.** If `S13/PRED` exists and is an ancestor of HEAD, T3 is done.

---

## T4 — p13 flight tooling, guards and live smokes (Claude)

Files (all in S13, not git):
- **`fly13.sh NAME`** — `source $S12/header.inc; source $S12/t9.inc; S13=…`. Then:
  1. **PRED guard first, for every route, before DRY/SMOKE handling:**
     `P=$(tr -d '[:space:]' < "${P13_PRED_FILE:-$S13/PRED}")` (the override exists only for the §6.2 smoke); empty →
     `REFUSED(6): p13 PRED empty or missing`, exit 6; `git merge-base --is-ancestor "$P" HEAD` false →
     `REFUSED(6): p13 PRED $P is not an ancestor of HEAD`, exit 6.
  2. `^fresh/((psim|pwm|bwm)-s[012])$` or `^fresh/gru-[AB]$` → `exec bash $S12/fly.sh "$NAME"` (pinned, unedited;
     its own `S12/PRED` guard still runs).
  3. `^fresh/((psim|pwm|bwm)-s[012])-sel$` → look up the run in `docs/phases/13-frozen-gru-speed/selection.json`
     (the committed copy, via `$PY -c`); `fresh_flight` must equal `NAME` exactly, else
     `REFUSED(8): NAME not in selection.json`, exit 8. CK = its `ckpt`; then the same policy route as
     `S12/fly.sh` (copy its lines: read `train/$RUN/$CK/training.json` arm/task; ppo + `--ppo …/ppo.zip` or
     policy + `--policy …/policy.pt`; `+subgoal` suffix for `challenge+subgoal`), offset 420000, 150 episodes,
     OUT=`$R12/fresh/$RUN-sel`; `SMOKE=1` → offset 950000, 5 episodes, OUT=`~/p13-smoke/fly/$RUN-sel`;
     `DRY=1` prints `"$CTRL $OFFSET $EPISODES $OUT | $CMD"` and exits 0; then `absent`, `need`, `refuse_dirty`,
     busy check copied from `S12/fly.sh` (`if [ "${FLY_BATCH:-0}" = 1 ]; then refuse_busy "$BUSY_TRAIN"; else
     refuse_busy; fi`), fly (log `~/p13-logs/fly-<name>.log`), `goal-progress $OUT`, `check_flight.py $OUT $FIRST
     $EPISODES $CTRL` and exit with its rc.
  4. Anything else → `REFUSED(8): unknown name NAME`, exit 8.
- **`fly13_batch.sh LIST J`** — `refuse_busy` once at start; `export FLY_BATCH=1` (else parallel children refuse
  each other with REFUSED(9)); per name, a function `one` that: if the output exists and passes `check_flight.py`
  → skip, return 0; if it exists and fails → move it to `$R12/aborted/<name>-<epoch>` (as `S12/fly_batch.sh`
  does); then `bash "$S13/fly13.sh" "$NAME"` (absolute path — header.inc cds into REPO) and **`return $rc`**
  (never 0 on failure; rc 255 is mapped to 1 so xargs does not stop early). Fan-out
  `xargs -P $J -I{} bash -c 'one "$@"' _ {}` with `one` exported; **the batch exits non-zero if xargs does**;
  per-name rc to `~/p13-logs/batch.log`. `one` learns each name's output dir from the 4th field of
  `DRY=1 bash "$S13/fly13.sh" NAME` (so `SMOKE=1` batches check the smoke dirs), as `S12/fly_batch.sh` does.
- **`span_gate.py ROOT...`** — stdlib; a missing root → `MISSING ROOT <r>`, exit 2; walks each root for
  `episodes.csv`, reads the `layout_id` column, prints every file holding an id in [1420000, 1420149], exits 1 if
  any, else prints the roots scanned and `span clean (<k> files)`, exit 0. Called in WSL with `shopt -s nullglob`
  so an unmatched `~/p13-*` vanishes instead of becoming a literal path. `data/` holds no `episodes.csv`; the
  gate also reads every `data/**/manifest.json` `layout_offset`/episode range (if present) and refuses an overlap
  — if manifests carry no such field, that part is disclosed as vacuous in Deviations.

**Validation (known-good and known-bad, each recorded in Status):**
1. `DRY=1 fly13.sh fresh/bwm-s0-sel` → policy, offset 420000, 150, `.../fresh/bwm-s0-sel`, ckpt-t003 path;
   `DRY=1` on `fresh/psim-s0-sel` → ppo with ckpt-t015.
2. Refusals, each exit 8: `fresh/psim-s1-sel` (final, not in table), `fresh/bwm-s3-sel`, `fresh/foo`,
   `c/bwm-s0/ckpt-t003`.
3. `DRY=1 fly13.sh fresh/pwm-s0` passes through to S12 fly.sh (prints its route line).
4. Batch: a list `fresh/bwm-s0-sel` + `fresh/foo` under `DRY=1` → batch exit ≠ 0; a list of two valid names
   under DRY → 0.
5. Span gate: known-bad = a temp dir with an `episodes.csv` holding `layout_id` 1420005 → exit 1; known-good =
   the same with 1950000 → exit 0; a missing root → exit 2.

**Live smokes (spec §6.1–6.2, real WSL, real PyBullet):**
- §6.1 a list of `fresh/psim-s0-sel`, `fresh/pwm-s1-sel`, `fresh/bwm-s0-sel` through
  `SMOKE=1 fly13_batch.sh <list> 3` (exercises FLY_BATCH in parallel) → batch exit 0, each output a 5-row
  `episodes.csv` passing `check_flight.py`; `fly13.sh fresh/foo` exits 8.
- §6.2 PRED guard, never able to fly a real course: a temp file holding 508e6cb (`yikai-supermimic`, verified not
  an ancestor) → `P13_PRED_FILE=<tmp> DRY=1 SMOKE=1 fly13.sh fresh/bwm-s0-sel` exits 6; known-good: the same
  without the override → exit 0 and a DRY line. `S13/PRED` is never edited.
**No commit** (S13 is outside git). **Resume.** Re-run the validation list; it is idempotent (smoke outputs
refuse with 3 — delete `~/p13-smoke/` first).

---

## T5 — `scripts/phase13_score.py score` (Qwen)

**Interfaces** (added to `phase13_score.py`):
```python
ARMS = ("psim", "pwm", "bwm")
def load_fresh(d: Path) -> dict
    # reads d/"episodes.csv" (must have exactly one controller value) and d/"goal_progress.json" (one controller);
    # returns {"success": {lid: 1.0|0.0}, "collision": {...}, "timeout": {...}, "gp": {lid: gp}} with lid = int(layout_id),
    # booleans parsed from the strings "True"/"False"; ValueError if gp layout_ids != episodes layout_ids
def rates(f: dict) -> dict      # {"S","C","T","gp","n"}: means of each map, rounded to 9, n = len(success)
def score_fresh(r12: Path, selection: dict, overhead_seconds: float) -> dict
```
`score_fresh` returns:
All dir keys are relative to `r12` and start with `"fresh/"`. Every float below is `round(x, 9)`.
- `"table"`: `rates(load_fresh(r12 / d))` for the 9 finals `fresh/<arm>-s{0,1,2}` (required), every non-null
  `fresh_flight` in `selection["runs"]` (required), `fresh/gru-B` (required) and `fresh/gru-A` (optional: key
  present with value None if the dir is missing). A missing required dir raises `FileNotFoundError`.
- `"sel_dir"`: run → `selection["runs"][run]["fresh_flight"] or f"fresh/{run}"`.
- `"arms"`: `arms[kind][arm]` for kind in ("final", "sel"), arm in ARMS, over that kind's 3 seed dirs (final:
  `fresh/<arm>-sK`; sel: `sel_dir[<arm>-sK]`): `{"S", "C", "gp"}` = mean over courses of `arm_course_means` of that
  map, and `"spread_S"`, `"spread_C"`, `"spread_gp"` = `[min, max]` of the 3 per-seed `rates` values.
- `"paired"`: `paired[kind][arm]`: `"vs_gruB"` = `paired_compare(arm_course_means(success), gru-B success)`;
  `"vs_psim"` = `paired_compare(arm_course_means(success), psim same-kind arm_course_means(success))`, key absent
  for arm psim.
- `"P8"`: `sel.p8([(rates(sel_dir[f"bwm-s{k}"])["gp"], selection["runs"][f"bwm-s{k}"]["c_gp"]) for k in 0..2])`;
  `"P8_reported"`: `{"psim": value, "pwm": value}` computed the same way, no verdict.
- `"P9"`: `sel.p9(gru-B success, bwm sel arm_course_means(success))`.
  `"P10"`: `sel.p10(bwm sel arm_course_means(collision), psim sel arm_course_means(collision))`.
- `"near_best"`: run → `{"ckpt": nb["ckpt"], "marginal_seconds": nb["wall_seconds"], "total_seconds":
  nb["wall_seconds"] + (0.0 if run starts with "psim" else overhead_seconds)}` with
  `nb = selection["runs"][run]["near_best"]`.
CLI: `score --r12 --selection --overhead-seconds --out`; exit 3 if `--out` exists; `ValueError` or
`FileNotFoundError` → print `REFUSED(2): <message>`, write nothing, return 2; else mkdir parent, write, return 0.

**Red test** (appended to `tests/test_phase13_score.py`; literal):
```python
ROW = {"S": ("True", "False", "False", 1.0), "C": ("False", "True", "False", 0.3), "T": ("False", "False", "True", 0.5)}
PATTERNS = {"fresh/gru-B": "SSS", "fresh/psim-s0-sel": "SSC", "fresh/bwm-s0-sel": "SCC",
            "fresh/bwm-s1-sel": "SSC", "fresh/bwm-s2-sel": "CCC"}
for _k in range(3):
    PATTERNS.update({f"fresh/psim-s{_k}": "SSS", f"fresh/pwm-s{_k}": "SCT", f"fresh/bwm-s{_k}": "CCT",
                     f"fresh/pwm-s{_k}-sel": "SST"})


def put_fresh(r12, name, pattern, lids=None, ctrl="ppo"):
    d = r12 / name
    d.mkdir(parents=True)
    lids = lids or [1420000 + i for i in range(len(pattern))]
    lines = ["controller,layout_id,success,collision,timeout"]
    gps = []
    for lid, k in zip(lids, pattern):
        s, c, t, g = ROW[k]
        lines.append(f"{ctrl},{lid},{s},{c},{t}")
        gps.append(g)
    (d / "episodes.csv").write_text("\n".join(lines) + "\n")
    (d / "goal_progress.json").write_text(json.dumps(
        {ctrl: {"mean_gp": sum(gps) / len(gps), "episodes": len(gps), "gp": gps, "layout_ids": lids}}))


def selection():
    runs = {}
    for k in range(3):
        runs[f"psim-s{k}"] = {"ckpt": "ckpt-t015" if k == 0 else "ckpt-final", "c_gp": 0.9, "wall_seconds": 100.0,
                              "fresh_flight": "fresh/psim-s0-sel" if k == 0 else None,
                              "near_best": {"ckpt": "ckpt-t010", "c_gp": 0.88, "wall_seconds": 80.0}}
        runs[f"pwm-s{k}"] = {"ckpt": "ckpt-t010", "c_gp": 0.7, "wall_seconds": 300.0, "fresh_flight": f"fresh/pwm-s{k}-sel",
                             "near_best": {"ckpt": "ckpt-t007", "c_gp": 0.69, "wall_seconds": 250.0}}
        runs[f"bwm-s{k}"] = {"ckpt": "ckpt-t003", "c_gp": 0.6, "wall_seconds": 50.0, "fresh_flight": f"fresh/bwm-s{k}-sel",
                             "near_best": {"ckpt": "ckpt-t002", "c_gp": 0.59, "wall_seconds": 40.0}}
    return {"rule": "x", "runs": runs}


def tree(root, skip=(), odd=None):
    for name, pattern in PATTERNS.items():
        if name not in skip:
            put_fresh(root, name, pattern, lids=[1420000, 1420001, 1420003] if name == odd else None)
    sel_path = root / "sel.json"
    sel_path.write_text(json.dumps(selection()))
    return ["score", "--r12", str(root), "--selection", str(sel_path), "--overhead-seconds", "100", "--out",
            str(root / "out" / "s13.json")]


def test_score_fresh_known_good(tmp_path):
    tree(tmp_path)
    got = score.score_fresh(tmp_path, selection(), 100.0)
    assert got["table"]["fresh/gru-A"] is None
    b0 = got["table"]["fresh/bwm-s0-sel"]
    assert (b0["S"], b0["C"], b0["T"], b0["n"]) == (0.333333333, 0.666666667, 0.0, 3)
    assert b0["gp"] == pytest.approx(1.6 / 3, abs=1e-9)
    assert got["sel_dir"]["psim-s1"] == "fresh/psim-s1" and got["sel_dir"]["bwm-s2"] == "fresh/bwm-s2-sel"
    assert got["arms"]["sel"]["bwm"]["S"] == pytest.approx(1 / 3, abs=1e-9)
    assert got["arms"]["sel"]["bwm"]["spread_S"] == [0.0, 0.666666667]
    assert got["arms"]["final"]["pwm"]["C"] == pytest.approx(1 / 3, abs=1e-9)
    vs = got["paired"]["sel"]["bwm"]["vs_psim"]
    assert (vs["mean"], vs["losses"]) == (-0.555555556, 3)
    assert "vs_psim" not in got["paired"]["sel"]["psim"]
    assert got["P8"] == {"value": -0.066666667, "verdict": "holds"}
    assert got["P9"]["mean"] == 0.666666667 and got["P9"]["verdict"] == "holds"
    assert got["P10"] == {"bwm": 0.666666667, "psim": 0.111111111, "verdict": "holds"}
    assert got["near_best"]["psim-s0"]["total_seconds"] == 80.0
    assert got["near_best"]["bwm-s0"] == {"ckpt": "ckpt-t002", "marginal_seconds": 40.0, "total_seconds": 140.0}


def test_score_cli_writes_then_refuses_overwrite(tmp_path):
    args = tree(tmp_path)
    assert score.main(args) == 0
    assert json.loads((tmp_path / "out" / "s13.json").read_text())["P10"]["verdict"] == "holds"
    assert score.main(args) == 3


def test_score_cli_refuses_mismatched_courses(tmp_path):
    args = tree(tmp_path, odd="fresh/pwm-s1-sel")
    assert score.main(args) == 2 and not (tmp_path / "out" / "s13.json").exists()


def test_score_cli_refuses_missing_gru_b(tmp_path):
    args = tree(tmp_path, skip=("fresh/gru-B",))
    assert score.main(args) == 2
```
Hand values (recorded so the review can check them): bwm sel seeds SCC/SSC/CCC → per-seed S 1/3, 2/3, 0; gp
0.533…, 0.766…, 0.3; P8 diffs vs c_gp 0.6 = −0.0667, +0.1667, −0.3 → median −0.066666667 → holds (finals CCT, gp
0.3667, would give −0.2333 → falsified, so the "P8 reads finals" mutant goes red). P9: gru-B 1,1,1 minus bwm sel
course means 2/3, 1/3, 0 → mean 0.666666667. P10: bwm sel collision course means 1/3, 2/3, 1 → 0.666666667; psim
sel (SSC, SSS, SSS) collision 0, 0, 1/3 → 0.111111111. vs_psim: (2/3−1, 1/3−1, 0−2/3) → −0.555555556, 3 losses.

Touch only: `scripts/phase13_score.py`.
**Acceptance.** sha check; 4 new tests pass (phase13 total 11 + 4 + 4 = 19); ruff clean; diff reviewed; Claude
mutants, each red: gru-B optional; `sel_dir` returns `fresh/<run>-sel` for psim-s1; P8 reads the final's fresh gp;
`total_seconds` adds overhead to psim — killed 4/4.
**Commit** `Phase 13 T5: phase13_score score subcommand (fresh table, paired compares, P8-P10)`.

---

## T6 — D1 hidden-state drift (Qwen pure fns; Claude driver + run)

**Interfaces** (`scripts/phase13_d1.py`, numpy + scipy):
```python
def fit_reference(h: np.ndarray, ridge: float = 1e-4) -> tuple[np.ndarray, np.ndarray]
    # mu = h.mean(0); sigma = np.cov(h, rowvar=False) (ddof 1) + ridge * I; returns (mu, np.linalg.inv(sigma))
def mahalanobis(h, mu, sigma_inv) -> np.ndarray     # sqrt(einsum((h-mu) @ sigma_inv * (h-mu))) per row
def nn_distance(query, ref, chunk=4096) -> np.ndarray       # Euclidean distance of each query row to its nearest ref row
def nn_self_distance(ref, chunk=4096) -> np.ndarray         # same, excluding each row itself
    # both: float64; rows of the query in chunks q = query[i0:i0+chunk];
    # d2 = (q**2).sum(1)[:, None] + (ref**2).sum(1)[None] - 2 * q @ ref.T; np.maximum(d2, 0); in nn_self set
    # d2[k, i0 + k] = inf for each chunk row k; result = sqrt(d2.min(1)). Never broadcast q[:, None] - ref[None]
    # (36k x 36k x 128 would need ~1 TB). Peak memory <= chunk * len(ref) * 8 B.
def normalised_nn(query, ref) -> float              # median(nn_distance(query, ref)) / median(nn_self_distance(ref))
def summarise(h, mu, sigma_inv, ref) -> dict        # {"maha_median", "maha_p90", "nn_norm_median"} (floats)
def d1_reading(per_seed: dict[str, dict]) -> dict
    # per_seed[seed] = {"final": d, "sel": d, "curve": [(d, c_gp), ...]}; a seed supports iff final > sel and
    # scipy.stats.spearmanr(ds, gps).statistic < 0 (NaN -> not support);
    # {"supporting": sorted(supporting seeds), "reading": "support" if len >= 2 else "weakened"}
```
**Red test** `tests/test_phase13_d1.py` (literal):
```python
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("phase13_d1", Path(__file__).parents[1] / "scripts/phase13_d1.py")
d1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d1)


def test_fit_reference_hand():
    mu, inv = d1.fit_reference(np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]))
    assert mu == pytest.approx([1.0, 1.0])
    assert inv == pytest.approx(np.diag([1 / (4 / 3 + 1e-4)] * 2))


def test_mahalanobis_hand():
    got = d1.mahalanobis(np.array([[2.0, 1.0], [0.0, 0.0]]), np.zeros(2), np.diag([0.25, 1.0]))
    assert got == pytest.approx([np.sqrt(2.0), 0.0])


def test_nn_distances():
    assert d1.nn_distance(np.array([[1.0, 0.0], [3.0, 4.0]]), np.array([[0.0, 0.0], [3.0, 0.0]]), chunk=1) == pytest.approx([1.0, 4.0])
    assert d1.nn_self_distance(np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]]), chunk=2) == pytest.approx([1.0, 1.0, 4.0])


def test_normalised_nn():
    ref = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
    assert d1.normalised_nn(np.array([[0.0, 2.0], [1.0, 3.0]]), ref) == pytest.approx(2.5)


def test_known_good_and_bad_on_gaussian():
    rng = np.random.default_rng(0)
    fit, held = rng.normal(size=(2000, 8)), rng.normal(size=(2000, 8))
    mu, inv = d1.fit_reference(fit)
    good = d1.summarise(held[:500], mu, inv, held[500:])
    bad = d1.summarise(held[:500] + rng.normal(scale=2.0, size=(500, 8)), mu, inv, held[500:])
    assert 2.0 < good["maha_median"] < 3.5 and bad["maha_median"] > good["maha_median"] * 1.5
    assert bad["nn_norm_median"] > good["nn_norm_median"]


def test_d1_reading():
    up = {"final": 3.0, "sel": 1.0, "curve": [(1.0, 0.9), (2.0, 0.5), (3.0, 0.1)]}
    flat = {"final": 1.0, "sel": 1.0, "curve": [(1.0, 0.9), (1.0, 0.5), (1.0, 0.1)]}
    assert d1.d1_reading({"0": up, "1": up, "2": flat}) == {"supporting": ["0", "1"], "reading": "support"}
    assert d1.d1_reading({"0": up, "1": flat, "2": flat})["reading"] == "weakened"
    tie = {"final": 1.0, "sel": 1.0, "curve": [(1.0, 0.9), (2.0, 0.5), (3.0, 0.1)]}
    assert d1.d1_reading({"0": up, "1": tie, "2": flat}) == {"supporting": ["0"], "reading": "weakened"}
```
Touch only: `scripts/phase13_d1.py` (functions only; Qwen must not write `main`).

**Claude driver** (`main` in the same file, written after the review; seams named here):
- Model: `dreamnav/model.py::load_world_model($GRU, "cuda")`; calibration
  `dreamnav/model.py::checkpoint_calibration(checkpoint)[:2]` (as the dream-replay command in cli.py uses it).
- Windows: `StartWindows($DC dirs, subgoal=True)` (burn-in 5); starts =
  `np.random.default_rng(0).choice(windows.starts, 2000, replace=False)` (the D0 draw in
  `dreamnav/dream.py::dream_replay`). **Split by episode**, not by window (overlapping windows of one episode
  would put near-identical h in both halves and shrink the NN normaliser): episodes =
  sorted unique `windows.episode[starts]` (with the data directory as part of the key if `episode` is per
  directory); `np.random.default_rng(13).permutation` of them, first half = fit; a window belongs to its
  episode's half.
- Real h: per window s, teacher-force `model.step` over `fed[s-5:e]`, `actions[s-5:e]`, e = min(segment_end[s],
  s + 100), keep h after each step t ∈ [s, e). Steps beyond s+100 are not used (spec says "every h_t";
  disclosed — 100 is DreamVecEnv's max_steps). Check on one window that the step-wise final h equals
  `model.forward(...)[2]` (atol 1e-5).
- Imagined h: `DreamVecEnv` built exactly as `dreamnav/cli.py` train-speed builds it (the
  `DreamVecEnv(world, StartWindows(...), config, n_envs, ...)` call), with `n_envs=1024`, `device="cuda"`, config
  from the checkpoint's `training.json["env_config"]`; 1024 starts = `np.random.default_rng(2).choice(U, 1024,
  replace=False)` where U = `np.unique` of all step indices t ∈ [s, e) of held-out windows that are in
  `windows.starts`; the same starts for every checkpoint; `reset_to(arange(1024), starts)`; 16 steps.
  Policy actions as `dreamnav/evaluate.py` flies them: B-wm `policy.py::load_policy(ckpt/policy.pt)` and its own
  returned mean/std/clip; P-wm `PPO.load(ckpt/ppo.zip)` + `VecNormalize.load(ckpt/vecnormalize.pkl, venv)` with
  `training=False`, `norm_reward=False`, `predict(..., deterministic=True)`.
  **Terminal h is kept** (implausible exits are B-wm's suspected collapse mode): before each `env.step(a)`,
  under `torch.inference_mode()`, compute `_, _, h_next = model.step(env.fed, a, env.hidden)` and record
  `h_next[0]` for every env alive before this step; then call `env.step`. Check each step that for envs not done,
  `h_next` equals `env.hidden` after the step (atol 1e-6); a mismatch stops the run.
- Record peak RSS and GPU memory of the run in Status.
- Checkpoints: every `ckpt-t*` + `ckpt-final` of bwm-s{0,1,2} and pwm-s{0,1,2}.
- Output `runs/phase13/d1.json`: reference level (held-out real vs itself), per run per ckpt `summarise(...)`,
  and `d1_reading` for B-wm and P-wm using **maha_median** as "the distance" (spec §3.7 leaves the metric open;
  nn_norm reading reported beside it — disclosed in results).
- Known-good/bad on real data: held-out real h `maha_median` within 20% of the fit half's; real h + N(0, σ=std
  of h) noise scores ≥ 1.5×. Record both numbers in Status.

**Acceptance.** sha check; 6 tests pass; ruff clean on the file (after the driver too); Claude mutants: ridge
dropped; nn_self includes self; reading threshold `>= 2` → `>= 1`; d1 `final > sel` → `>=` — killed 4/4;
driver run completes, d1.json written, known-good/bad recorded.
`cp runs/phase13/d1.json docs/phases/13-frozen-gru-speed/d1.json` (runs/ is gitignored).
**Commit** `Phase 13 T6: D1 hidden-state drift distances and driver`.
**Resume.** If `runs/phase13/d1.json` exists, the run is done.

---

## T7 — span gate and fresh flights (Claude; live)

1. `git status --short dreamnav scripts` empty; HEAD contains T6.
2. Span gate: `span_gate.py runs data` (Windows side, via WSL path) and `span_gate.py ~/p12-* ~/p13-*` in WSL →
   both exit 0. A hit stops the phase for the user.
3. `S13/t7_list.txt` = `fresh/psim-s0 … fresh/bwm-s2` (9), `fresh/gru-B`, `fresh/gru-A` (last; first to drop).
4. `fly13_batch.sh S13/t7_list.txt 4` (run_in_background). Batch exit 0 and 11 × `flight OK`.
**Acceptance.** Each of the 11 outputs passes `check_flight.py OUT 1420000 150 CTRL`. **Resume.** Re-run the
batch; it skips passing outputs.

## T8 — score12 (Claude)
1. `sha256sum` of the five pinned files (spec §2 table, first 16 hex) — all equal, else a Deviation is written
   before scoring.
2. `$PY $S12/score12.py runs/phase12` → `score.json`, `curves.csv`, no `REFUSED`.
3. Cross-check: the selection recomputed from `curves.csv` in-curve rows with `select_checkpoint` equals
   `selection.json` ckpts for all 9 runs.
4. `cp runs/phase12/score.json docs/phases/13-frozen-gru-speed/score12.json`; commit
   `Phase 13 T8: pre-registered score12 output (finals, P0-P7)`.

## T9 — `-sel` flights (Claude; live)
`S13/t9_list.txt` = the 7 `fresh_flight` values from `selection.json`; `fly13_batch.sh S13/t9_list.txt 4`.
**Acceptance.** Batch exit 0; 7 × `check_flight.py` OK.

## T10 — real scoring (Claude; live smoke §6.4)
1. `S13/accounting.py` writes `runs/phase13/overhead.json`:
   `{"gru_train": 1528.978` (`runs/world-v2-matrix/mixed+mpc-lead5/seed0/training.json["seconds"]`),
   `"calibration": null` (not recorded anywhere → Deviation, not estimated), `"data_train"`: sum of `seconds` in
   `data/<dir>/train/manifest.json` over the GRU's 4 `data_sources` (review computed 4026.5 s; uncapped — the GRU
   used 150k of the 200k flights-local/flights-challenge transitions; disclosed), `"data_val"`: the same over the
   4 `val/manifest.json` (review: 874.5 s; these are inside the 460,564), `"transitions": 460564`
   (400,242 train + 60,322 val, from the same training.json), `"total": gru_train + data_train + data_val}`.
   A manifest without `seconds` is listed under `"not_counted"`.
2. The same script writes **crossing totals**: for every run with a non-None score12
   `crossings["minute"][run]` (B-wm s1/s2 cross per the review), marginal = minute × 60 and total = marginal +
   overhead `total` for wm arms (P-sim: total = marginal); transitions to crossing: sim_transitions at the
   crossing point, + 460,564 for wm arms under total accounting. Read the exact score.json shape before coding.
3. `S13/curves13.py` writes `runs/phase13/curves13.json`: per run, per C curve point, mean of
   `c/<run>/<ckpt>/episodes.csv` `return` (spec §3.2 env return, Part 21 secondary curve).
4. `$PY scripts/phase13_score.py score --r12 runs/phase12 --selection docs/phases/13-frozen-gru-speed/selection.json
   --overhead-seconds <overhead total> --out runs/phase13/score13.json` → exit 0, no `REFUSED` (live smoke §6.4).
5. Copy `score13.json`, `overhead.json`, `curves13.json` to `docs/phases/13-frozen-gru-speed/`; commit
   `Phase 13 T10: fresh scoring, P8-P10, total accounting`.

## T11 — figures and results (Claude)
- `S13/figures.py` (matplotlib, WSL) writes `docs/phases/13-frozen-gru-speed/fig{1..5}.png` per spec §3.5
  (fig 4 carries D1's maha_median on a second axis; drop order applies). Fig 1 has marginal and total wall-clock
  panels; fig 2 x = sim transitions (+ 460,564 for wm arms).
- Env return (curves13.json) goes in `results.md` as a table (per run: return at sel and at final), source cited.
- `results.md`: P0–P10 each with number and source file/key; P7 as "not testable (no P-wm seed reached the
  target)" + literal `p7` output; D0, P1; both accountings; Amendment A with sel beside finals; seed spread;
  B-wm vs SuperMimic note (spec §3.1); D1 section per `d1_notes.md` (leads with the P-wm control; whole-curve
  Spearman limitation beside the "weakened" verdict; exploratory post-peak rho labelled exploratory; reference-set caveat); Deviations (pre-filled: spec line refs for fly_batch.sh L13–14 and
  pred.inc 11 lines; calibration time unrecorded; D1 metric choice; plus anything from execution).
- Commit `Phase 13 T11: results and figures`.

## T12 — close-out (Claude)
1. Gates after the last code change: `bash $S12/pytest.sh` → 0 failed, passed = **833** (808 + T1 11 + T2 4 +
   T5 4 + T6 6); ruff total ≤ 195, clean on touched files.
2. Goldens: `bash $S12/t0_goldens.sh ~/p13-smoke/t12`; `golden_same.py` on gru-B and ppo against
   `~/dreamnav-golden/p12/` → both exit 0; versions equal T0 (SB3 2.9.2, gymnasium 1.4.0, torch 2.15.0+cu132).
3. Part 21 outcomes, then Part 22 outcomes appended to predictions.md (CRLF, `### Part 2x outcomes (added
   <date>, after all flights; the text above is unchanged)` format, sources line, bullets) via `S13/add_outcomes.py`
   with the same CRLF asserts as T3.
4. Phase 12 plan Status: T17 and T18 rows → "done in phase 13 (<sha>)".
5. Commit `Phase 13 T12: Part 21/22 outcomes, phase 12 close-out`; `git checkout main && git merge --no-ff
   yikai-frozen-gru-speed -m "Merge phase 13 frozen-GRU speed"`; **no push**; ask the user about the fork.
6. Memory note `dreamnav-phase-13-frozen-gru-speed.md` + MEMORY.md line (courses 1420000–1420149 spent);
   `continuation.md` updated (12r stays paused at T7) or deleted if nothing remains.

## Time
T1–T2 ~1.5 h, T3–T4 ~1.5 h, T5–T6 ~2.5 h, T7 ~1 h machine, T8 15 min, T9 ~40 min machine, T10–T11 ~2 h, T12 ~1 h.

## Deviations
(filled during execution; pre-known: spec §9 line refs are stale — `fly_batch.sh` rc-0-on-refusal is at L13–14
and `pred.inc` is 11 lines; calibration time is unrecorded.)
- T4: `span_gate.py` maps a manifest's `layout_offset` through its `split` (`SPLIT_OFFSET`, as `layout_seed`); 6 of 23
  data manifests carry a range (e.g. `test-mpc-sparse` offset 420000 = ids 2420000+, not the fresh span). The plan's
  wording assumed val ids; validated with known-bad val 419990+20 and known-good test 420000.
- T5: mutant "gru-B optional" (drop it from the required list) is equivalent, not a test gap: `paired[*][*].vs_gruB`
  and P9 load `fresh/gru-B` too, so a missing dir still raises FileNotFoundError -> rc 2. Recorded killed 3/3 + 1 equivalent.
- T7: WSL span gate run as `span_gate.py ~/p12-*/ ~/p13-*/` (trailing `/`): the plan's `~/p12-*` also matches loose files
  (`~/p12-fly-s0.out` etc.), which the gate rightly rejects as `MISSING ROOT` (exit 2). Directories only, clean.
- T10: `curves13.json` covers all 117 T16 C flights: 111 for the 9 runs (incl. P-sim `ckpt-n*` points) plus phase 12's
  6-point smoke run `c/s0`, kept under `smoke_runs`. `data_val` sums the GRU's 4 `val_sources` manifests (the 4 training
  dirs have no/partial `val/`), = review's 874.5 s.

## Review fold (rev 2, adversarial plan review 2026-12-04)
The reviewer reproduced the spec §3.3 table from `runs/phase12` read-only (all 9 picks, no tie decides any), 117
C points = `t16_list.txt`, the five pinned hashes, 808 collected tests, S12/PRED ancestor, 508e6cb not an
ancestor, and every T1/T2/T6 hand value. All 18 findings accepted:
1 batch children refused each other (FLY_BATCH export + BUSY_TRAIN); 2 env return curve (T10 curves13);
3 total accounting incl. data_val, 460,564 transitions and crossing totals (T10); 4 T5 test made literal, gate
count 833; 5 T2 fixture separates near_best from select; 6 T6 tie case kills the `>=` mutant; 7 D1 keeps terminal
h via `model.step` before `env.step`; 8 NN distance via the Gram form, chunked; 9 §6.2 smoke DRY+SMOKE with an
override file; 10 batch absolute path, `return $rc`, aborted/ move; 11 span gate missing-root exit 2, nullglob,
data/ manifests; 12 D1 policy seams match evaluate.py, `checkpoint_calibration` in model.py; 13 episode-level
split, unique starts, s+100 disclosed; 14 mkdir of out parent; 15 d1.json copied to docs; 16 plan committed at
approval, status commits separate from T3; 17 spread_C/spread_gp; 18 two more ValueError lines in T1.
