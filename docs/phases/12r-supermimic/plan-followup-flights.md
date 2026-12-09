# Phase 12r follow-up final test: flight-script changes — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** APPROVED by the user 2026-12-08 (Wilson interval, paired difference as written, `--span final` refused in code).

**Goal:** Let `final_fly.py` fly the 24 saves of spec 14.5 on courses 1440000–1440149 into one stamped file, and let `final_part2.py` turn that file into the outcome table and the F1/F2/F3 verdicts of spec 14.6/14.11.

**Architecture:** Both scripts get a required `--span` flag that picks a named constant (`final` = 1430000–1430149, `followup` = 1440000–1440149); the free `--courses` option of `final_fly.py` is removed. With `--span followup`, `final_fly.py` takes the saves from a committed run-list file, checks every label copied from job 63732 against that job's `FINAL.json`, and stamps the output file with commit, workers and host so a second commit or host cannot add rows. `final_part2.py --span followup` reads only that file (plus, optionally, the rented run directories for the supporting curve rows) and prints rows, totals and verdicts. The `--span final` paths keep their behaviour and output format.

**Tech Stack:** Python 3.12, pytest, standard library only in the new code (`json`, `math`, `os`, `statistics`).

**Spec:** `docs/phases/12r-supermimic/spec.md` section 14 (14.5, 14.6, 14.11, 14.12). Freeze commit `a989e4e`.

**Who does what:** Tasks 1–5 are delegated to local Qwen, one task per delegation; Claude reviews every diff. Tasks 0 and 6 stay on Claude (parking state, mutants, gates, run sheet).

## Global Constraints

- The flight code is not touched: `fly_s`, `fly_ppo`, `_fly`, `flights`, `make_pool`, `score_s`, `score_ppo` in `scripts/p12r/final_fly.py` stay byte-identical (spec 14.5: "same flight script apart from the span and the list of runs").
- No threshold other than these, copied from spec 14.11/14.12: F1 drop 15 of 150; F2 360 of 450 and each seed ≥ 100; F3 margin 45; two-seed (seeds 1 and 2): F1 both runs, F2 240 of 300 and each ≥ 100, F3 margin 30; control bands ≤ 45 / 46–225 / > 225; parked = outcome `timeout` with gp ≥ 0.90; supporting goal-progress limit 0.10; sim-to-sim limit 0.05 (report only).
- Arm names, exact: `S-mlp-nosucc`, `S-mlp`, `P-gpu`, `P-sim`. S-gru is not in the follow-up.
- A counting variant run has final save `ckpt-074999`.
- `--span final` output stays `{"rows": [...]}` with no other key.
- `final_fly.py` refuses a spent span: `SPENT = ("final",)`, checked first in `main`; no command-line option switches it off (the old tests empty `SPENT` by monkeypatch). `final_part2.py --span final` only reads and is not refused.
- Every refusal is a `ValueError` raised before any flight and before any write.
- Tests run in WSL: `bash scripts/p12r/pytest.sh <args>`. Ruff baseline 322 (no new findings). Line length as in the files (≤ 120).
- Commits: one line, no trailers. Nothing is pushed.
- The scripts are loaded by file path in tests; do not add imports between the two scripts.

## Review Focus

Each line is pinned by a test in the task named.

1. A killed follow-up job is continued with another `--workers`, commit or host → refused, file unchanged (Task 3).
2. The follow-up file path already holds rows without a stamp, or rows of the old span → refused (Task 3).
3. A run-list label differs from job 63732's, or the reference file lacks the row → refused before any flight (Task 2).
4. A rented run that did not reach `ckpt-074999` → refused; with fewer than three variant runs in the file the verdicts read "not evaluated (n < 3)" (Tasks 2 and 5).
5. A variant run whose final and best-on-C picks are the same save → flown once, copied, and F1 passes for it (Tasks 3 and 4).
6. `final_part2.py --span followup` before the GPU-simulator rows exist → table and verdicts print, the gap list is empty (Task 5).

## File Structure

| File | Change |
|---|---|
| `scripts/p12r/final_fly.py` | `--span`, no `--courses`; `list_targets`, `stamp_meta`; follow-up wiring in `main` |
| `scripts/p12r/final_part2.py` | `SPANS`, `check_rows(rows, lids)`; `tally` and the verdict functions; `build_followup`, `render_followup`; `--span` in `main` |
| `scripts/p12r/followup-runs.json` | new: the 12 runs of spec 14.5 |
| `tests/test_sm_final_fly.py` | adapted to `--span`; new follow-up flight tests |
| `tests/test_sm_final_part2.py` | `--span final` in the `main` tests; `check_rows` span test |
| `tests/test_sm_followup.py` | new: tally, verdicts, build, render |
| `scripts/p12r/p2t17c_mutants.sh`, `p2t17d_mutants.sh` | Claude: source strings updated, new mutants |
| `docs/phases/12r-supermimic/cluster-runsheet.md` | Claude: "Follow-up final test" section |

---

### Task 0 (Claude): prepare the delegation

- [ ] Confirm `git status --short` shows only `?? .claude/` and HEAD is `5f4197c`.
- [ ] Mount for Qwen only `scripts/p12r/`, `tests/`, `data/planned-ranges.json`, `dreamnav/` (read) — `runs/` (weights, the real `FINAL.json`) and `.claude/` are outside the mount for every delegation.

---

### Task 1: the span is a named constant chosen by `--span`

**Files:**
- Modify: `scripts/p12r/final_fly.py` (lines 1–19 docstring, 34, 185–196)
- Modify: `scripts/p12r/final_part2.py` (lines 34, 126–136, 278–286)
- Test: `tests/test_sm_final_fly.py`, `tests/test_sm_final_part2.py`

**Interfaces:**
- Produces, in both scripts: `FINAL_IDS` (unchanged), `FOLLOWUP_IDS = tuple(range(1440000, 1440150))`, `SPANS = {"final": FINAL_IDS, "followup": FOLLOWUP_IDS}`.
- Produces in `final_part2.py`: `check_rows(rows, lids=FINAL_IDS) -> list`.
- `final_fly.py` argparse: `--span` (`required=True, choices=sorted(SPANS)`); `--courses` no longer exists.
- Produces in `final_fly.py` only: `SPENT = ("final",)`; `main` raises `ValueError(f"span {a.span} is spent: no new flights on it")` as its first statement after `parse_args` when `a.span in SPENT`.
- `final_part2.py` argparse: `--span` (`required=True, choices=sorted(SPANS)`); in this task `--span followup` raises `ValueError("--span followup is not built yet")` (Task 5 replaces it).

- [ ] **Step 1: adapt the helpers of `tests/test_sm_final_fly.py`**

Replace `argv` (lines 62–65) and add the fixture below it:

```python
def argv(root, sim, *more, span="final", final=None):
    return ["--runs", str(root / "runs"), "--select", str(root / "select"), "--psim-train", str(root / "psim"),
            "--final", str(final or root / "o" / "FINAL.json"), "--sim", sim, "--workers", "1",
            "--span", span, *more]


FULL_SPAN = {"test_constants", "test_spans_are_the_registered_ranges",
             "test_default_courses_are_the_fresh_span_and_the_file_fits_final_part2",
             "test_workers_are_passed_to_the_flights_and_capped_by_the_courses"}


@pytest.fixture(autouse=True)
def small_spans(request, monkeypatch):
    """Two courses per span, except in the tests that pin the real spans."""
    if request.function.__name__ in FULL_SPAN:
        return
    monkeypatch.setitem(ff.SPANS, "final", (1430000, 1430001))
    monkeypatch.setitem(ff.SPANS, "followup", (1440000, 1440001))


@pytest.fixture(autouse=True)
def unspent(request, monkeypatch):
    """The old tests still fly the spent span; only the refusal test sees the real rule."""
    if request.function.__name__ != "test_the_spent_span_is_refused":
        monkeypatch.setattr(ff, "SPENT", ())
```

Then change exactly these call sites (nothing else in the existing tests):

| Test (old line) | Change |
|---|---|
| `test_success_count_counts_successes` (219) | add `monkeypatch.setitem(ff.SPANS, "final", (1430000, 1430001, 1430003))` as the line before `ff.main`; call `argv(tmp_path, "pybullet")` |
| `test_the_courses_of_a_trial_file_do_not_pass_as_the_span` (316) | add `monkeypatch.setitem(ff.SPANS, "final", ff.FINAL_IDS)` as the line before `with pytest.raises`; call `argv(tmp_path, "pybullet")` |
| `test_default_courses_are_...` (433, 436) | drop `courses=""` from both calls |
| `test_default_psim_train_is_the_phase_12_directory` (463) | add `monkeypatch.setitem(ff.SPANS, "final", (1430000,))` before `ff.main`; replace `"--courses", "1430000"` with `"--span", "final"` |
| `test_workers_are_passed_...` (484–494) | append `"--span", "final"` to `base`; before the third `ff.main` add `monkeypatch.setitem(ff.SPANS, "final", (1430000, 1430001, 1430002))`; drop `"--courses", "1430000,1430001,1430002"` |

- [ ] **Step 2: write the new tests in `tests/test_sm_final_fly.py`**

Replace `test_constants` and add two tests after it:

```python
def test_constants():
    assert ff.FINAL_IDS == tuple(range(1430000, 1430150)) and len(ff.FINAL_IDS) == 150
    assert ff.FOLLOWUP_IDS == tuple(range(1440000, 1440150)) and len(ff.FOLLOWUP_IDS) == 150
    assert ff.SPANS == {"final": ff.FINAL_IDS, "followup": ff.FOLLOWUP_IDS}
    assert fp.SPANS == ff.SPANS and fp.FOLLOWUP_IDS == ff.FOLLOWUP_IDS
    assert ff.SEEDS == (0, 1, 2)
    assert ff.PICKS == ("final", "best_on_c", "median_of_last3")


def test_spans_are_the_registered_ranges():
    planned = {r["name"]: (r["first"], r["last"]) for r in json.loads(
        (P12R.parents[1] / "data" / "planned-ranges.json").read_text(encoding="utf-8"))}
    assert (ff.FINAL_IDS[0], ff.FINAL_IDS[-1]) == planned["phase 12r final test"]
    assert (ff.FOLLOWUP_IDS[0], ff.FOLLOWUP_IDS[-1]) == planned["phase 12r follow-up final test"]


@pytest.mark.parametrize("extra", [[], ["--span", "1440000"], ["--span", "final", "--courses", "1430000"]])
def test_the_span_is_a_name_and_there_is_no_courses_option(tmp_path, monkeypatch, extra):
    make_tree(tmp_path)
    calls = patch_bullet(monkeypatch)
    base = [x for x in argv(tmp_path, "pybullet") if x not in ("--span", "final")]
    with pytest.raises(SystemExit):
        ff.main(base + extra)
    assert calls == [] and not (tmp_path / "o").exists()


def test_the_spent_span_is_refused(tmp_path, monkeypatch):
    assert ff.SPENT == ("final",)
    make_tree(tmp_path)
    calls = patch_bullet(monkeypatch)
    with pytest.raises(ValueError, match="span final is spent: no new flights on it"):
        ff.main(argv(tmp_path, "pybullet"))
    assert calls == [] and not (tmp_path / "o").exists()
```

- [ ] **Step 3: write the new tests in `tests/test_sm_final_part2.py`**

Add after the existing `check_rows` tests:

```python
def test_check_rows_takes_the_span():
    rows = [{"arm": "S-mlp", "seed": 0, "pick": "final", "sim": "pybullet", "lids": list(fp.FOLLOWUP_IDS)}]
    assert fp.check_rows(rows, fp.FOLLOWUP_IDS) == rows
    with pytest.raises(ValueError, match="is not on 1430000-1430149"):
        fp.check_rows(rows)
    rows[0]["lids"] = IDS
    with pytest.raises(ValueError, match="is not on 1440000-1440149"):
        fp.check_rows(rows, fp.FOLLOWUP_IDS)


def test_main_needs_a_span(tmp_path):
    with pytest.raises(SystemExit):
        fp.main(["--runs", "r", "--select", "s", "--final", "f"])
```

In the existing `main` tests (lines 477–509) add `"--span", "final"` to every argument list passed to `fp.main`.

- [ ] **Step 4: run, expect failures**

Run: `bash scripts/p12r/pytest.sh tests/test_sm_final_fly.py tests/test_sm_final_part2.py -q`
Expected: FAIL (`AttributeError: ... has no attribute 'SPANS'`, `unrecognized arguments: --span`).

- [ ] **Step 5: implement**

`final_fly.py`: after line 34 add `FOLLOWUP_IDS` and `SPANS` as in Interfaces (comment on `FOLLOWUP_IDS`: `# spec 14.4`). Delete the `--courses` argument; add `p.add_argument("--span", required=True, choices=sorted(SPANS), help="the named course span")`. Line 196 becomes `lids = list(SPANS[a.span])`. After `SPANS` add `SPENT = ("final",)  # flown by job 63732; never again`. In `main`, the first statement after `a = p.parse_args(argv)` is `if a.span in SPENT: raise ValueError(f"span {a.span} is spent: no new flights on it")` (on two lines). Add no option, environment variable or argument that changes `SPENT`. In the docstring replace both `[--courses a,b,c]` with `--span final|followup` and remove no other sentence.

`final_part2.py`: same two constants after line 34. `check_rows(rows, lids=FINAL_IDS)`: compare with `list(lids)` and report `f"row {key} is not on {lids[0]}-{lids[-1]}"`. `main`: add the `--span` argument; after `parse_args`, `if a.span != "final": raise ValueError("--span followup is not built yet")`.

- [ ] **Step 6: run, expect pass**

Run: `bash scripts/p12r/pytest.sh tests/test_sm_final_fly.py tests/test_sm_final_part2.py -q`
Expected: all pass, 0 failed.

- [ ] **Step 7: commit**

```bash
git add scripts/p12r/final_fly.py scripts/p12r/final_part2.py tests/test_sm_final_fly.py tests/test_sm_final_part2.py
git commit -m "Phase 12r: final-test span is a named constant chosen by --span"
```

---

### Task 2: the run list, the reference check, arm `S-mlp-nosucc`

**Files:**
- Create: `scripts/p12r/followup-runs.json`
- Modify: `scripts/p12r/final_fly.py` (new constants after `FILES`; `targets` lines 84–87; new function after `targets`)
- Test: `tests/test_sm_final_fly.py`

**Interfaces:**
- Produces: `LIST_ARMS = ("S-mlp-nosucc", "S-mlp", "P-gpu", "P-sim")`, `LAST_SAVE = "ckpt-074999"`, `ROOTS = ("runs", "psim")`.
- Produces: `check_files(out) -> list` — the loop of `targets` lines 84–87 moved into a function that returns `out`; `targets` ends with `return check_files(out)`.
- Produces: `list_targets(run_list, runs, select_dir, psim_train, reference_rows) -> list` — the same target dicts as `targets` (`arm, seed, pick, label, dir, kind`), in run-list order, picks in `PICKS` order.

Run-list file format: `{"rows": [entry, ...]}`; an entry has exactly the keys `arm, seed, kind, root, run, labels`. `labels` is either the string `"select"` (labels are read from `SELECT_DIR/<run>.json`, keys `final`, `best_on_c`, `median_of_last3`) or an object `{pick: label}`. Save directory: `RUNS/<run>/<label>` for root `runs`, `PSIM_TRAIN/<run>/<label>` for root `psim`.

`list_targets` rules, each a `ValueError` whose message starts `run list:` (checked in this order per entry):
1. keys are not exactly the six → `run list: entry {i} has keys {sorted(keys)}`
2. `arm` not in `LIST_ARMS`, `kind` not in `FILES`, `root` not in `ROOTS` → `run list: entry {i} has unknown arm/kind/root`
3. `(arm, seed)` already seen → `run list: {arm} s{seed} appears twice`
4. `labels == "select"` if and only if `arm == "S-mlp-nosucc"`, else → `run list: {arm} s{seed} labels must be {'"select"' or 'literal'}`
5. select labels: `final` is not `LAST_SAVE` → `run list: {run} final save is {label}, not ckpt-074999`
6. literal labels: keys not a subset of `PICKS`, or `final` absent → `run list: {arm} s{seed} has picks {sorted(keys)}`
7. literal labels: no reference row with `(arm, seed, pick, "pybullet")` → `run list: {arm} s{seed} {pick} is not in the reference file`
8. literal labels: reference label differs → `run list: {arm} s{seed} {pick} is {label}, the reference flew {ref_label}`

It ends with `return check_files(out)`.

- [ ] **Step 1: create `scripts/p12r/followup-runs.json`**

```json
{"rows": [
 {"arm": "S-mlp-nosucc", "seed": 0, "kind": "s", "root": "runs", "run": "rent-mlp-s0-nosucc", "labels": "select"},
 {"arm": "S-mlp-nosucc", "seed": 1, "kind": "s", "root": "runs", "run": "rent-mlp-s1-nosucc", "labels": "select"},
 {"arm": "S-mlp-nosucc", "seed": 2, "kind": "s", "root": "runs", "run": "rent-mlp-s2-nosucc", "labels": "select"},
 {"arm": "S-mlp", "seed": 0, "kind": "s", "root": "runs", "run": "mlp-s0",
  "labels": {"final": "ckpt-074999", "best_on_c": "ckpt-004000", "median_of_last3": "ckpt-072000"}},
 {"arm": "S-mlp", "seed": 1, "kind": "s", "root": "runs", "run": "mlp-s1",
  "labels": {"final": "ckpt-074999", "best_on_c": "ckpt-052000", "median_of_last3": "ckpt-068000"}},
 {"arm": "S-mlp", "seed": 2, "kind": "s", "root": "runs", "run": "mlp-s2",
  "labels": {"final": "ckpt-074999", "best_on_c": "ckpt-016000", "median_of_last3": "ckpt-064000"}},
 {"arm": "P-gpu", "seed": 0, "kind": "ppo", "root": "runs", "run": "ppo-s0", "labels": {"final": "ckpt-000307200000"}},
 {"arm": "P-gpu", "seed": 1, "kind": "ppo", "root": "runs", "run": "ppo-s1", "labels": {"final": "ckpt-000307200000"}},
 {"arm": "P-gpu", "seed": 2, "kind": "ppo", "root": "runs", "run": "ppo-s2", "labels": {"final": "ckpt-000307200000"}},
 {"arm": "P-sim", "seed": 0, "kind": "ppo", "root": "psim", "run": "psim-s0", "labels": {"final": "ckpt-final"}},
 {"arm": "P-sim", "seed": 1, "kind": "ppo", "root": "psim", "run": "psim-s1", "labels": {"final": "ckpt-final"}},
 {"arm": "P-sim", "seed": 2, "kind": "ppo", "root": "psim", "run": "psim-s2", "labels": {"final": "ckpt-final"}}
]}
```

- [ ] **Step 2: write the failing tests (append to `tests/test_sm_final_fly.py`)**

```python
# rented runs: seed 0 best = final, seed 1 median = best, seed 2 all different
RENT = {0: ("ckpt-074999", "ckpt-074999", "ckpt-072000"),
        1: ("ckpt-074999", "ckpt-052000", "ckpt-052000"),
        2: ("ckpt-074999", "ckpt-016000", "ckpt-064000")}


def add_rented(root):
    """make_tree plus the three rented runs, a run list and a reference file; returns (run_list, reference)."""
    runs, select, _ = make_tree(root)
    entries, ref = [], []
    for s in range(3):
        for label in set(RENT[s]):
            d = runs / f"rent-mlp-s{s}-nosucc" / label
            d.mkdir(parents=True)
            (d / "actor.pt").write_bytes(b"")
            (d / "meta.json").write_text("{}", encoding="utf-8")
        (select / f"rent-mlp-s{s}-nosucc.json").write_text(json.dumps(
            dict(zip(ff.PICKS, RENT[s], strict=True), rows=[])), encoding="utf-8")
        entries.append({"arm": "S-mlp-nosucc", "seed": s, "kind": "s", "root": "runs",
                        "run": f"rent-mlp-s{s}-nosucc", "labels": "select"})
    for s in range(3):
        entries.append({"arm": "S-mlp", "seed": s, "kind": "s", "root": "runs", "run": f"mlp-s{s}",
                        "labels": dict(zip(ff.PICKS, PICKS[s], strict=True))})
        ref += [{"arm": "S-mlp", "seed": s, "pick": p, "sim": "pybullet", "label": lab}
                for p, lab in zip(ff.PICKS, PICKS[s], strict=True)]
    for arm, root_name, run, label in (("P-gpu", "runs", "ppo-s{}", P_FINAL), ("P-sim", "psim", "psim-s{}", "ckpt-final")):
        for s in range(3):
            entries.append({"arm": arm, "seed": s, "kind": "ppo", "root": root_name, "run": run.format(s),
                            "labels": {"final": label}})
            ref.append({"arm": arm, "seed": s, "pick": "final", "sim": "pybullet", "label": label})
    (root / "list.json").write_text(json.dumps({"rows": entries}), encoding="utf-8")
    (root / "ref.json").write_text(json.dumps({"rows": ref}), encoding="utf-8")
    return entries, ref


def listed(root, entries, ref):
    return ff.list_targets({"rows": entries}, root / "runs", root / "select", root / "psim", ref)


def test_list_constants():
    assert ff.LIST_ARMS == ("S-mlp-nosucc", "S-mlp", "P-gpu", "P-sim")
    assert ff.LAST_SAVE == "ckpt-074999" and ff.ROOTS == ("runs", "psim")


def test_list_targets_are_the_24_saves_in_list_order(tmp_path):
    entries, ref = add_rented(tmp_path)
    got = listed(tmp_path, entries, ref)
    assert len(got) == 24
    assert [(t["arm"], t["seed"], t["pick"]) for t in got[:4]] == [
        ("S-mlp-nosucc", 0, "final"), ("S-mlp-nosucc", 0, "best_on_c"), ("S-mlp-nosucc", 0, "median_of_last3"),
        ("S-mlp-nosucc", 1, "final")]
    assert got[2] == {"arm": "S-mlp-nosucc", "seed": 0, "pick": "median_of_last3", "label": "ckpt-072000",
                      "dir": str(tmp_path / "runs" / "rent-mlp-s0-nosucc" / "ckpt-072000"), "kind": "s"}
    assert got[9] == {"arm": "S-mlp", "seed": 0, "pick": "final", "label": "ckpt-002999",
                      "dir": str(tmp_path / "runs" / "mlp-s0" / "ckpt-002999"), "kind": "s"}
    assert got[18]["dir"] == str(tmp_path / "runs" / "ppo-s0" / P_FINAL) and got[18]["kind"] == "ppo"
    assert got[23] == {"arm": "P-sim", "seed": 2, "pick": "final", "label": "ckpt-final",
                       "dir": str(tmp_path / "psim" / "psim-s2" / "ckpt-final"), "kind": "ppo"}
    assert all(t["arm"] != "S-gru" for t in got)


def test_the_committed_run_list_is_the_12_runs_of_spec_14_5():
    rows = json.loads((P12R / "followup-runs.json").read_text(encoding="utf-8"))["rows"]
    assert [(r["arm"], r["seed"], r["run"]) for r in rows] == (
        [("S-mlp-nosucc", s, f"rent-mlp-s{s}-nosucc") for s in range(3)]
        + [("S-mlp", s, f"mlp-s{s}") for s in range(3)] + [("P-gpu", s, f"ppo-s{s}") for s in range(3)]
        + [("P-sim", s, f"psim-s{s}") for s in range(3)])
    assert [r["labels"] for r in rows[:3]] == ["select"] * 3
    assert [r["labels"] for r in rows[3:6]] == [
        {"final": "ckpt-074999", "best_on_c": "ckpt-004000", "median_of_last3": "ckpt-072000"},
        {"final": "ckpt-074999", "best_on_c": "ckpt-052000", "median_of_last3": "ckpt-068000"},
        {"final": "ckpt-074999", "best_on_c": "ckpt-016000", "median_of_last3": "ckpt-064000"}]
    assert [r["labels"] for r in rows[6:]] == [{"final": "ckpt-000307200000"}] * 3 + [{"final": "ckpt-final"}] * 3
    assert all(set(r) == {"arm", "seed", "kind", "root", "run", "labels"} for r in rows)


def edit(entries, i, **change):
    out = [dict(e) for e in entries]
    out[i].update(change)
    return out


@pytest.mark.parametrize("i, change, message", [
    (0, {"extra": 1}, "run list: entry 0 has keys"),
    (0, {"arm": "S-gru"}, "run list: entry 0 has unknown arm/kind/root"),
    (6, {"kind": "sb3"}, "run list: entry 6 has unknown arm/kind/root"),
    (9, {"root": "tmp"}, "run list: entry 9 has unknown arm/kind/root"),
    (1, {"seed": 0}, "run list: S-mlp-nosucc s0 appears twice"),
    (0, {"labels": {"final": "ckpt-074999"}}, "run list: S-mlp-nosucc s0 labels must be"),
    (3, {"labels": "select"}, "run list: S-mlp s0 labels must be"),
    (3, {"labels": {"best_on_c": "ckpt-001000"}}, "run list: S-mlp s0 has picks"),
    (6, {"labels": {"final": P_FINAL, "last": P_FINAL}}, "run list: P-gpu s0 has picks"),
    (4, {"labels": {"final": "ckpt-002999", "best_on_c": "ckpt-002000", "median_of_last3": "ckpt-001000"}},
     "run list: S-mlp s1 best_on_c is ckpt-002000, the reference flew ckpt-001000"),
    (6, {"labels": {"final": "ckpt-000004096000"}},
     "run list: P-gpu s0 final is ckpt-000004096000, the reference flew ckpt-000307200000"),
])
def test_a_bad_run_list_stops_the_tool(tmp_path, i, change, message):
    entries, ref = add_rented(tmp_path)
    with pytest.raises(ValueError, match=message):
        listed(tmp_path, edit(entries, i, **change), ref)


def test_a_label_missing_from_the_reference_stops_the_tool(tmp_path):
    entries, ref = add_rented(tmp_path)
    ref = [r for r in ref if (r["arm"], r["seed"]) != ("P-sim", 1)]
    with pytest.raises(ValueError, match="run list: P-sim s1 final is not in the reference file"):
        listed(tmp_path, entries, ref)


def test_a_gpusim_reference_row_does_not_count(tmp_path):
    entries, ref = add_rented(tmp_path)
    ref = [dict(r, sim="gpusim") if r["arm"] == "P-gpu" else r for r in ref]
    with pytest.raises(ValueError, match="run list: P-gpu s0 final is not in the reference file"):
        listed(tmp_path, entries, ref)


def test_a_rented_run_that_did_not_reach_the_last_save_stops_the_tool(tmp_path):
    entries, ref = add_rented(tmp_path)
    (tmp_path / "select" / "rent-mlp-s1-nosucc.json").write_text(json.dumps(
        {"final": "ckpt-052000", "best_on_c": "ckpt-052000", "median_of_last3": "ckpt-052000"}), encoding="utf-8")
    with pytest.raises(ValueError, match="run list: rent-mlp-s1-nosucc final save is ckpt-052000, not ckpt-074999"):
        listed(tmp_path, entries, ref)


def test_a_listed_save_that_is_missing_stops_the_tool(tmp_path):
    entries, ref = add_rented(tmp_path)
    (tmp_path / "runs" / "rent-mlp-s2-nosucc" / "ckpt-016000" / "actor.pt").unlink()
    with pytest.raises(ValueError, match="S-mlp-nosucc s2 best_on_c: no actor.pt in"):
        listed(tmp_path, entries, ref)
```

- [ ] **Step 3: run, expect failures**

Run: `bash scripts/p12r/pytest.sh tests/test_sm_final_fly.py -q -k "list or rented or reference"`
Expected: FAIL with `AttributeError: ... 'list_targets'` / `'LIST_ARMS'`; the committed-run-list test passes.

- [ ] **Step 4: implement** the constants, `check_files` and `list_targets` exactly as in Interfaces. `main` is not changed in this task.

- [ ] **Step 5: run, expect pass**

Run: `bash scripts/p12r/pytest.sh tests/test_sm_final_fly.py -q`
Expected: all pass.

- [ ] **Step 6: commit**

```bash
git add scripts/p12r/final_fly.py scripts/p12r/followup-runs.json tests/test_sm_final_fly.py
git commit -m "Phase 12r: run list with reference-checked labels for the follow-up flights"
```

---

### Task 3: follow-up flights into one stamped file

**Files:**
- Modify: `scripts/p12r/final_fly.py` (`main`, docstring; new function before `main`)
- Test: `tests/test_sm_final_fly.py`

**Interfaces:**
- Consumes: `SPANS`, `list_targets`, `targets`, `check_stored`.
- Produces: `stamp_meta(meta, has_rows, span, sim, stamp) -> dict`.
  - `meta is None` and `has_rows` → `ValueError("the file holds rows without a stamp")`
  - `meta is None` → start from `{"span": span}`
  - `meta["span"] != span` → `ValueError(f"the file is of span {meta['span']}")`
  - `sim in meta and meta[sim] != stamp` → `ValueError(f"{sim} rows were flown with {meta[sim]}, this call is {stamp}")`
  - returns `{**meta, sim: stamp}`
- New arguments: `--run-list` (default `""`), `--reference` (default `""`), `--commit` (default `""`).
- Follow-up file: `{"meta": {"span": "followup", "pybullet": {"commit", "workers", "host"}, "gpusim": {"commit", "host"}}, "rows": [...]}`.

`main` rules:
- `--span followup`: all three of `--run-list`, `--reference`, `--commit` must be non-empty, else `ValueError("--span followup needs --run-list, --reference and --commit")`. `want = list_targets(_read(a.run_list), a.runs, a.select, a.psim_train, _read(a.reference)["rows"])`.
- `--span final`: any of the three non-empty → `ValueError("--run-list, --reference and --commit go with --span followup")`. `want = targets(...)` as now; the file stays `{"rows": rows}`; a stored file with a `"meta"` key → `ValueError("the file is of span followup")`.
- Stamp: `host = os.environ.get("SLURM_JOB_PARTITION") or "pc"`; pybullet stamp `{"commit": a.commit, "workers": a.workers, "host": host}`; gpusim stamp `{"commit": a.commit, "host": host}`.
- Order in follow-up mode: read file → `check_stored` → `stamp_meta` → gpusim gate → flights. Every `_write` in follow-up mode writes `{"meta": meta, "rows": rows}`. All refusals happen before the first flight and leave the file untouched.

- [ ] **Step 1: write the failing tests (append to `tests/test_sm_final_fly.py`)**

```python
def fargv(root, sim, *more, commit="abc123", workers="1"):
    return ["--runs", str(root / "runs"), "--select", str(root / "select"), "--psim-train", str(root / "psim"),
            "--final", str(root / "o" / "FINAL.json"), "--sim", sim, "--workers", workers, "--span", "followup",
            "--run-list", str(root / "list.json"), "--reference", str(root / "ref.json"), "--commit", commit, *more]


def followup_flown(tmp_path, monkeypatch):
    add_rented(tmp_path)
    monkeypatch.delenv("SLURM_JOB_PARTITION", raising=False)
    calls = patch_bullet(monkeypatch)
    assert ff.main(fargv(tmp_path, "pybullet")) == 0
    return calls


def stored(root):
    return json.loads((root / "o" / "FINAL.json").read_text(encoding="utf-8"))


def test_followup_flies_24_rows_on_the_followup_span(tmp_path, monkeypatch):
    calls = followup_flown(tmp_path, monkeypatch)
    data = stored(tmp_path)
    assert data["meta"] == {"span": "followup", "pybullet": {"commit": "abc123", "workers": 1, "host": "pc"}}
    rows = data["rows"]
    assert len(rows) == 24 and all(r["lids"] == [1440000, 1440001] for r in rows)
    assert {r["arm"] for r in rows} == set(ff.LIST_ARMS)
    assert {c[3] for c in calls} == {1440000, 1440001}
    # seed 0: best = final, seed 1: median = best -> 2 saves copied; original S-mlp: 2 more
    assert len(calls) == (24 - 4) * 2
    nosucc0 = [r for r in rows if (r["arm"], r["seed"]) == ("S-mlp-nosucc", 0)]
    assert nosucc0[0]["gps"] == nosucc0[1]["gps"] and nosucc0[0]["label"] == nosucc0[1]["label"] == "ckpt-074999"
    assert fp.check_rows(rows, (1440000, 1440001)) == rows


def test_followup_real_span_is_1440000_to_1440149(tmp_path, monkeypatch):
    add_rented(tmp_path)
    monkeypatch.setitem(ff.SPANS, "followup", ff.FOLLOWUP_IDS)
    calls = patch_bullet(monkeypatch)
    assert ff.main(fargv(tmp_path, "pybullet")) == 0
    assert [c[3] for c in calls[:150]] == list(range(1440000, 1440150))
    assert fp.check_rows(stored(tmp_path)["rows"], fp.FOLLOWUP_IDS)
    with pytest.raises(ValueError, match="is not on 1430000-1430149"):
        fp.check_rows(stored(tmp_path)["rows"])


def test_followup_host_is_the_slurm_partition(tmp_path, monkeypatch):
    add_rented(tmp_path)
    monkeypatch.setenv("SLURM_JOB_PARTITION", "n2c48m24")
    patch_bullet(monkeypatch)
    assert ff.main(fargv(tmp_path, "pybullet")) == 0
    assert stored(tmp_path)["meta"]["pybullet"]["host"] == "n2c48m24"


@pytest.mark.parametrize("drop", ["--run-list", "--reference", "--commit"])
def test_followup_needs_its_three_inputs(tmp_path, monkeypatch, drop):
    add_rented(tmp_path)
    calls = patch_bullet(monkeypatch)
    args = fargv(tmp_path, "pybullet")
    i = args.index(drop)
    with pytest.raises(ValueError, match="--span followup needs --run-list, --reference and --commit"):
        ff.main(args[:i] + args[i + 2:])
    assert calls == [] and not (tmp_path / "o").exists()


@pytest.mark.parametrize("extra", [["--run-list", "x"], ["--reference", "x"], ["--commit", "x"]])
def test_the_final_span_takes_no_followup_input(tmp_path, monkeypatch, extra):
    make_tree(tmp_path)
    calls = patch_bullet(monkeypatch)
    with pytest.raises(ValueError, match="go with --span followup"):
        ff.main(argv(tmp_path, "pybullet", *extra))
    assert calls == []


def refused_followup(tmp_path, monkeypatch, message, *args, **kw):
    text = (tmp_path / "o" / "FINAL.json").read_text(encoding="utf-8")
    calls = patch_bullet(monkeypatch)
    with pytest.raises(ValueError, match=message):
        ff.main(fargv(tmp_path, *args, **kw))
    assert calls == [] and (tmp_path / "o" / "FINAL.json").read_text(encoding="utf-8") == text


def half_flown(tmp_path, monkeypatch):
    followup_flown(tmp_path, monkeypatch)
    data = stored(tmp_path)
    data["rows"] = data["rows"][:5]
    (tmp_path / "o" / "FINAL.json").write_text(json.dumps(data), encoding="utf-8")


def test_a_killed_followup_job_continues(tmp_path, monkeypatch):
    half_flown(tmp_path, monkeypatch)
    calls = patch_bullet(monkeypatch)
    assert ff.main(fargv(tmp_path, "pybullet")) == 0
    assert len(stored(tmp_path)["rows"]) == 24 and 0 < len(calls) < 40


def test_another_commit_cannot_add_rows(tmp_path, monkeypatch):
    half_flown(tmp_path, monkeypatch)
    refused_followup(tmp_path, monkeypatch, "pybullet rows were flown with", "pybullet", commit="def456")


def test_another_worker_count_cannot_add_rows(tmp_path, monkeypatch):
    half_flown(tmp_path, monkeypatch)
    refused_followup(tmp_path, monkeypatch, "pybullet rows were flown with", "pybullet", workers="2")


def test_another_host_cannot_add_rows(tmp_path, monkeypatch):
    half_flown(tmp_path, monkeypatch)
    monkeypatch.setenv("SLURM_JOB_PARTITION", "n2c48m24")
    refused_followup(tmp_path, monkeypatch, "pybullet rows were flown with", "pybullet")


def test_rows_without_a_stamp_stop_the_tool(tmp_path, monkeypatch):
    half_flown(tmp_path, monkeypatch)
    data = stored(tmp_path)
    del data["meta"]
    (tmp_path / "o" / "FINAL.json").write_text(json.dumps(data), encoding="utf-8")
    refused_followup(tmp_path, monkeypatch, "the file holds rows without a stamp", "pybullet")


def test_a_row_from_the_other_span_stops_the_tool(tmp_path, monkeypatch):
    half_flown(tmp_path, monkeypatch)
    data = stored(tmp_path)
    data["rows"][3]["lids"] = [1430000, 1430001]
    (tmp_path / "o" / "FINAL.json").write_text(json.dumps(data), encoding="utf-8")
    refused_followup(tmp_path, monkeypatch, "other courses", "pybullet")


def test_a_followup_file_is_not_continued_as_the_final_span(tmp_path, monkeypatch):
    followup_flown(tmp_path, monkeypatch)
    text = (tmp_path / "o" / "FINAL.json").read_text(encoding="utf-8")
    calls = patch_bullet(monkeypatch)
    with pytest.raises(ValueError):
        ff.main(argv(tmp_path, "pybullet"))
    assert calls == [] and (tmp_path / "o" / "FINAL.json").read_text(encoding="utf-8") == text


def test_followup_gpusim_flies_the_12_finals_after_all_pybullet_rows(tmp_path, monkeypatch):
    half_flown(tmp_path, monkeypatch)
    patch_gpusim(monkeypatch)
    with pytest.raises(ValueError, match="of 24 PyBullet rows are missing"):
        ff.main(fargv(tmp_path, "gpusim"))
    patch_bullet(monkeypatch)
    assert ff.main(fargv(tmp_path, "pybullet")) == 0
    calls, pools = patch_gpusim(monkeypatch)
    assert ff.main(fargv(tmp_path, "gpusim", commit="def456")) == 0
    data = stored(tmp_path)
    sim_rows = [r for r in data["rows"] if r["sim"] == "gpusim"]
    assert len(sim_rows) == 12 and all(r["pick"] == "final" for r in sim_rows) and len(calls) == 12
    assert pools == [[1440000, 1440001]]
    assert data["meta"]["gpusim"] == {"commit": "def456", "host": "pc"}
    assert data["meta"]["pybullet"] == {"commit": "abc123", "workers": 1, "host": "pc"}


def test_the_final_span_file_has_no_meta(tmp_path, monkeypatch):
    flown_bullet(tmp_path, monkeypatch)
    assert set(stored(tmp_path)) == {"rows"}
```

- [ ] **Step 2: run, expect failures**

Run: `bash scripts/p12r/pytest.sh tests/test_sm_final_fly.py -q -k "followup or commit or worker_count or host or stamp or other_span or no_meta"`
Expected: FAIL (`unrecognized arguments: --run-list`), except `test_the_final_span_file_has_no_meta`, which passes.

- [ ] **Step 3: implement** `stamp_meta` and the `main` rules of Interfaces. Extend the module docstring with one paragraph that names `--span followup`, the three inputs, the run-list format and the stamp. Do not change lines 109–181.

- [ ] **Step 4: run, expect pass**

Run: `bash scripts/p12r/pytest.sh tests/test_sm_final_fly.py -q`
Expected: all pass.

- [ ] **Step 5: commit**

```bash
git add scripts/p12r/final_fly.py tests/test_sm_final_fly.py
git commit -m "Phase 12r: follow-up flights into one file stamped with commit, workers and host"
```

---

### Task 4: outcome split and verdict functions

**Files:**
- Modify: `scripts/p12r/final_part2.py` (new constants after `P_CKPT`; new functions after `final_gp`; `import math`)
- Create: `tests/test_sm_followup.py`

**Interfaces (all in `final_part2.py`):**
- `PARKED_GP = 0.90`, `F1_DROP = 15`, `CONTROL_BANDS = (45, 225)`
- `THREE = {"seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100, "f3_margin": 45}`
- `TWO = {"seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 100, "f3_margin": 30}`
- `tally(row) -> dict`: `{"n", "success", "parked", "collision", "other_timeout", "gp"}`; parked = outcome `"timeout"` with `gps[i] >= PARKED_GP` (no `TOL`); `gp` = `float(row["gp"])`. `ValueError(f"row {key} has outcome {x}")` for an outcome other than `success`, `collision`, `timeout`; `ValueError(f"row {key} has {len(gps)} gps for {len(outcomes)} outcomes")` when `gps`, `outcomes` and `lids` differ in length.
- `f1(finals, bests, need) -> dict`: successes per run; `{"ok": [f >= b - F1_DROP, ...], "pass": sum(ok) >= need}`.
- `f2(finals, total_min, seed_min) -> dict`: `{"total": sum(finals), "pass": total >= total_min and min(finals) >= seed_min}`.
- `f3(variant, pgpu, margin) -> dict`: totals; `{"diff": variant - pgpu, "pass": variant >= pgpu - margin}`.
- `control_reading(total) -> str`: `"collapse repeated"` if `total <= 45`, `"collapse partly repeated"` if `total <= 225`, else `"collapse did not repeat"`.
- `wilson(k, n) -> list`: `[lo, hi]`, the Wilson score interval with `z = 1.96`.
- `paired_diff(variant_rows, pgpu_rows) -> dict`: rows are FINAL rows on the same courses. Per course `d = (successes of the variant rows on it) - (successes of the P-gpu rows on it)`; `diff = sum(d)`; `half = 1.96 * statistics.stdev(d) * math.sqrt(len(d))`; returns `{"diff": diff, "lo": diff - half, "hi": diff + half}`. `ValueError("paired rows are on different courses")` if any row's `lids` differs from the first row's.

- [ ] **Step 1: write the failing tests — create `tests/test_sm_followup.py`**

```python
import importlib.util
import json
from pathlib import Path

import pytest

P12R = Path(__file__).resolve().parents[1] / "scripts" / "p12r"
_spec = importlib.util.spec_from_file_location("final_part2", P12R / "final_part2.py")
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)

IDS = list(range(1440000, 1440150))


def row(arm, seed, pick, sim="pybullet", success=0, parked=0, collision=0, label=None, lids=IDS):
    """A FINAL row: `success` successes first, then parked timeouts, collisions, and plain timeouts."""
    n = len(lids)
    outcomes = (["success"] * success + ["timeout"] * parked + ["collision"] * collision
                + ["timeout"] * (n - success - parked - collision))
    gps = [1.0] * success + [0.95] * parked + [0.3] * collision + [0.5] * (n - success - parked - collision)
    return {"arm": arm, "seed": seed, "pick": pick, "sim": sim, "label": label or f"L-{pick}",
            "gp": sum(gps) / n, "lids": list(lids), "gps": gps, "outcomes": outcomes}


def test_constants():
    assert fp.PARKED_GP == 0.90 and fp.F1_DROP == 15 and fp.CONTROL_BANDS == (45, 225)
    assert fp.THREE == {"seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100, "f3_margin": 45}
    assert fp.TWO == {"seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 100, "f3_margin": 30}


def test_tally_splits_the_timeouts_at_0_90():
    r = row("S-mlp", 0, "final", success=10, parked=120, collision=5)
    assert fp.tally(r) == {"n": 150, "success": 10, "parked": 120, "collision": 5, "other_timeout": 15,
                           "gp": r["gp"]}
    r["gps"][10], r["gps"][11], r["gps"][12] = 0.90, 0.8999, 0.99
    assert fp.tally(r)["parked"] == 119 and fp.tally(r)["other_timeout"] == 16
    r["outcomes"][0], r["gps"][0] = "collision", 0.99          # a collision with high gp is not parked
    assert fp.tally(r)["collision"] == 6 and fp.tally(r)["parked"] == 119 and fp.tally(r)["success"] == 9


def test_tally_refuses_a_broken_row():
    r = row("S-mlp", 0, "final", success=10)
    r["outcomes"][3] = "parked"
    with pytest.raises(ValueError, match="has outcome parked"):
        fp.tally(r)
    r = row("S-mlp", 0, "final", success=10)
    r["gps"] = r["gps"][:-1]
    with pytest.raises(ValueError, match="has 149 gps for 150 outcomes"):
        fp.tally(r)


def test_f1_is_on_successes_with_a_drop_of_15():
    assert fp.f1([135, 100, 150], [150, 116, 150], 2) == {"ok": [True, False, True], "pass": True}
    assert fp.f1([134, 100, 150], [150, 116, 150], 2) == {"ok": [False, False, True], "pass": False}
    assert fp.f1([135, 100], [150, 115], 2) == {"ok": [True, True], "pass": True}
    assert fp.f1([135, 99], [150, 115], 2)["pass"] is False
    assert fp.f1([150, 150, 150], [10, 10, 10], 2)["pass"] is True      # final above best passes


def test_f2_needs_the_total_and_every_seed():
    assert fp.f2([120, 120, 120], 360, 100) == {"total": 360, "pass": True}
    assert fp.f2([120, 120, 119], 360, 100) == {"total": 359, "pass": False}
    assert fp.f2([150, 150, 99], 360, 100) == {"total": 399, "pass": False}
    assert fp.f2([150, 150, 100], 360, 100)["pass"] is True
    assert fp.f2([120, 120], 240, 100) == {"total": 240, "pass": True}
    assert fp.f2([140, 99], 240, 100)["pass"] is False


def test_f3_is_a_one_sided_margin():
    assert fp.f3(361, 406, 45) == {"diff": -45, "pass": True}
    assert fp.f3(360, 406, 45) == {"diff": -46, "pass": False}
    assert fp.f3(450, 406, 45) == {"diff": 44, "pass": True}
    assert fp.f3(240, 270, 30)["pass"] is True and fp.f3(239, 270, 30)["pass"] is False


def test_control_reading_bands():
    assert [fp.control_reading(t) for t in (0, 45, 46, 225, 226, 450)] == [
        "collapse repeated", "collapse repeated", "collapse partly repeated", "collapse partly repeated",
        "collapse did not repeat", "collapse did not repeat"]


def test_wilson_interval():
    lo, hi = fp.wilson(406, 450)
    assert lo == pytest.approx(0.8713, abs=5e-4) and hi == pytest.approx(0.9264, abs=5e-4)
    assert fp.wilson(0, 450)[0] == pytest.approx(0.0, abs=1e-12)
    assert fp.wilson(450, 450)[1] == pytest.approx(1.0, abs=1e-12)


def test_paired_diff_is_per_course():
    lids = [1440000, 1440001, 1440002, 1440003]
    v = [row("S-mlp-nosucc", s, "final", success=k, lids=lids) for s, k in enumerate((4, 4, 2))]
    p = [row("P-gpu", s, "final", success=k, lids=lids) for s, k in enumerate((4, 2, 2))]
    # per course: variant 3,3,2,2  P-gpu 3,3,1,1  -> d = 0,0,1,1
    got = fp.paired_diff(v, p)
    assert got["diff"] == 2
    half = 1.96 * (1 / 3) ** 0.5 * 2
    assert got["lo"] == pytest.approx(2 - half) and got["hi"] == pytest.approx(2 + half)
    p[1]["lids"] = lids[::-1]
    with pytest.raises(ValueError, match="paired rows are on different courses"):
        fp.paired_diff(v, p)
```

- [ ] **Step 2: run, expect failures**

Run: `bash scripts/p12r/pytest.sh tests/test_sm_followup.py -q`
Expected: FAIL with `AttributeError: ... 'PARKED_GP'` and similar.

- [ ] **Step 3: implement** the constants and the seven functions of Interfaces.

- [ ] **Step 4: run, expect pass**

Run: `bash scripts/p12r/pytest.sh tests/test_sm_followup.py tests/test_sm_final_part2.py -q`
Expected: all pass.

- [ ] **Step 5: commit**

```bash
git add scripts/p12r/final_part2.py tests/test_sm_followup.py
git commit -m "Phase 12r: parked split and F1-F3 verdict functions"
```

---

### Task 5: `final_part2.py --span followup`

**Files:**
- Modify: `scripts/p12r/final_part2.py` (new functions after `render`; `main`; docstring)
- Test: `tests/test_sm_followup.py`, `tests/test_sm_final_part2.py`

**Interfaces:**
- Consumes: `check_rows`, `tally`, `f1`, `f2`, `f3`, `control_reading`, `wilson`, `paired_diff`, `within`, `s_curve`, `transitions_to`, `THREE`, `TWO`, `SPANS`.
- `verdicts(rows, rule) -> dict` — PyBullet rows only. With `S = rule["seeds"]`, `fin[s]`/`best[s]` = successes of the `S-mlp-nosucc` `final`/`best_on_c` row of seed s, `pg[s]` = successes of the `P-gpu` `final` row:
  `{"evaluated": True, "seeds": list(S), "f1": f1(fin, best, rule["f1_need"]), "f1_gp": [within(gp_final, gp_best, 0.10) per seed], "f2": f2(fin, rule["f2_total"], rule["f2_seed"]), "f3": f3(sum(fin), sum(pg), rule["f3_margin"]), "final": fin, "best_on_c": best, "pgpu": pg}`.
- `build_followup(final_path, runs="", run_list="") -> dict` with exactly these keys:
  - `"span"`: `[1440000, 1440149]`
  - `"rows"`: per FINAL row, file order: `{arm, seed, pick, sim, label, **tally(row)}`
  - `"counting"`: sorted seeds that have an `S-mlp-nosucc` `final` `pybullet` row
  - `"three"`, `"two"`: `verdicts(rows, THREE)`, `verdicts(rows, TWO)` if `counting == [0, 1, 2]`, else each `{"evaluated": False}`
  - `"totals"`: for each arm in `("S-mlp-nosucc", "S-mlp", "P-gpu", "P-sim")` that has `final` `pybullet` rows: `{arm: {"per_seed": [successes by seed, ascending], "success": k, "n": n, "ci": wilson(k, n)}}`
  - `"control"`: `{"total": totals["S-mlp"]["success"], "reading": control_reading(total)}`
  - `"paired"`: `paired_diff(variant final pybullet rows, P-gpu final pybullet rows)`
  - `"sentence"`: `True` only if `three` is evaluated, its `f1` and `f2` pass, and `control["reading"] == "collapse repeated"`
  - `"depends_on_seed0"`: `True` only if both are evaluated and `three[k]["pass"] != two[k]["pass"]` for some `k` in `("f1", "f2", "f3")`
  - `"gap"`: for each `(arm, seed)` that has both a `pybullet` and a `gpusim` `final` row, file order of the gpusim rows: `{"name": f"{arm} s{seed}", "pybullet": gp, "gpusim": gp, "success_pybullet": k, "success_gpusim": k, "within": within(pb, gs, 0.05)}`; `[]` when there are no gpusim rows
  - `"curves"`: `[]` unless both `runs` and `run_list` are given; then for each run-list entry with arm `S-mlp-nosucc`: `{"run": entry["run"], **transitions_to(s_curve(Path(runs) / entry["run"]), 0.90)}`
  - It starts with `rows = check_rows(_read(final_path)["rows"], SPANS["followup"])`.
- `render_followup(result) -> list` — the lines below, in this order, with these exact formats (`W(x)` = `_word(x)`):

```python
f"FOLLOWUP span {span[0]}-{span[1]} (PyBullet unless marked)"
# per row:
f"ROW {arm} s{seed} {pick} {sim} {label} success={success}/{n} parked={parked} collision={collision} " \
f"other_timeout={other_timeout} gp={gp:.4f}"
# per arm of totals:
f"TOTAL {arm} final: {success}/{n} (95% {ci[0]:.3f}-{ci[1]:.3f}) per seed {' '.join(map(str, per_seed))}"
f"CONTROL S-mlp final: {total} -> {reading}"
f"PAIRED S-mlp-nosucc minus P-gpu: {diff:+d} (95% {lo:+.1f} to {hi:+.1f})"
# for (name, block) in (("three-seed", three), ("two-seed", two)):
#   not evaluated:
f"{name}: not evaluated (n < 3)"
#   evaluated:
f"{name} F1 no collapse (final >= best_on_c - 15): {W(f1['pass'])} final {final} best_on_c {best_on_c}"
f"{name} F1 goal progress within 0.10 (supporting): {f1_gp}"
f"{name} F2 final policy works: {W(f2['pass'])} total {f2['total']}"
f"{name} F3 within 0.10 of P-gpu (read with F2): {W(f3['pass'])} diff {f3['diff']:+d}"
f"SENTENCE no-late-collapse allowed: {sentence}"
f"THREE-SEED VERDICT DEPENDS ON SEED 0: {depends_on_seed0}"
# per gap entry:
f"GAP {name}: pybullet {pybullet:.4f} gpusim {gpusim:.4f} diff {pybullet - gpusim:+.4f} " \
f"success {success_pybullet} vs {success_gpusim} (limit 0.05, report only: {W(within)})"
# per curve entry:
f"CURVE {run} 0.9: {'crossed' if crossed else 'never'} transitions {transitions} wall_s {wall_s}"
```

- `main`: `--runs` and `--select` become `default=""`; add `--run-list` (default `""`). `--span final`: `ValueError("--span final needs --runs and --select")` if either is empty, then as now. `--span followup`: `result = build_followup(a.final, a.runs, a.run_list)`, print `render_followup(result)`, write `--out` as now.

- [ ] **Step 1: write the failing tests (append to `tests/test_sm_followup.py`)**

```python
def followup_rows(variant=((140, 140), (130, 140), (120, 120)), control=(5, 3, 2), pgpu=(136, 135, 135),
                  gpusim=True):
    """variant = per seed (final successes, best_on_c successes)."""
    rows = []
    for s, (fin, best) in enumerate(variant):
        rows += [row("S-mlp-nosucc", s, "final", success=fin, label="ckpt-074999"),
                 row("S-mlp-nosucc", s, "best_on_c", success=best, label="ckpt-052000"),
                 row("S-mlp-nosucc", s, "median_of_last3", success=best, label="ckpt-068000")]
    for s, k in enumerate(control):
        rows += [row("S-mlp", s, "final", success=k, parked=120, label="ckpt-074999"),
                 row("S-mlp", s, "best_on_c", success=90), row("S-mlp", s, "median_of_last3", success=20)]
    rows += [row("P-gpu", s, "final", success=k) for s, k in enumerate(pgpu)]
    rows += [row("P-sim", s, "final", success=140) for s in range(3)]
    if gpusim:
        rows += [row(r["arm"], r["seed"], "final", sim="gpusim", success=fp.tally(r)["success"] - 1)
                 for r in list(rows) if r["pick"] == "final"]
    return rows


def built(tmp_path, rows):
    (tmp_path / "F.json").write_text(json.dumps({"meta": {"span": "followup"}, "rows": rows}), encoding="utf-8")
    return fp.build_followup(tmp_path / "F.json")


def test_build_followup_all_pass(tmp_path):
    r = built(tmp_path, followup_rows())
    assert set(r) == {"span", "rows", "counting", "three", "two", "totals", "control", "paired", "sentence",
                      "depends_on_seed0", "gap", "curves"}
    assert r["span"] == [1440000, 1440149] and r["counting"] == [0, 1, 2] and len(r["rows"]) == 36
    assert r["rows"][9] == {"arm": "S-mlp", "seed": 0, "pick": "final", "sim": "pybullet", "label": "ckpt-074999",
                            "n": 150, "success": 5, "parked": 120, "collision": 0, "other_timeout": 25,
                            "gp": pytest.approx((5 + 120 * 0.95 + 25 * 0.5) / 150)}
    t = r["three"]
    assert t["evaluated"] and t["seeds"] == [0, 1, 2]
    assert t["final"] == [140, 130, 120] and t["best_on_c"] == [140, 140, 120] and t["pgpu"] == [136, 135, 135]
    assert t["f1"] == {"ok": [True, True, True], "pass": True}
    assert t["f2"] == {"total": 390, "pass": True} and t["f3"] == {"diff": -16, "pass": True}
    assert r["two"]["seeds"] == [1, 2] and r["two"]["f2"] == {"total": 250, "pass": True}
    assert r["two"]["f3"] == {"diff": -20, "pass": True}
    assert r["totals"]["S-mlp-nosucc"]["per_seed"] == [140, 130, 120]
    assert r["totals"]["P-gpu"]["success"] == 406 and r["totals"]["P-gpu"]["n"] == 450
    assert r["totals"]["P-gpu"]["ci"] == fp.wilson(406, 450)
    assert r["control"] == {"total": 10, "reading": "collapse repeated"}
    assert r["paired"]["diff"] == -16
    assert r["sentence"] is True and r["depends_on_seed0"] is False
    assert len(r["gap"]) == 12 and r["gap"][0]["name"] == "S-mlp-nosucc s0"
    assert r["gap"][0]["success_pybullet"] == 140 and r["gap"][0]["success_gpusim"] == 139
    assert r["curves"] == []


def test_verdicts_fail_at_the_thresholds(tmp_path):
    r = built(tmp_path, followup_rows(variant=((140, 140), (124, 140), (95, 111))))
    assert r["three"]["f1"] == {"ok": [True, False, False], "pass": False}
    assert r["three"]["f2"] == {"total": 359, "pass": False}
    assert r["three"]["f3"] == {"diff": -47, "pass": False}
    assert r["sentence"] is False


def test_the_sentence_needs_the_control_to_collapse(tmp_path):
    r = built(tmp_path, followup_rows(control=(20, 20, 6)))
    assert r["control"] == {"total": 46, "reading": "collapse partly repeated"}
    assert r["three"]["f1"]["pass"] and r["three"]["f2"]["pass"] and r["sentence"] is False


def test_the_two_seed_reading_can_disagree(tmp_path):
    # seed 0 carries the total: three-seed F2 passes (150+110+100 = 360), two-seed fails (210 < 240)
    r = built(tmp_path, followup_rows(variant=((150, 150), (110, 110), (100, 100))))
    assert r["three"]["f2"]["pass"] is True and r["two"]["f2"] == {"total": 210, "pass": False}
    assert r["depends_on_seed0"] is True


def test_fewer_than_three_variant_runs_are_not_evaluated(tmp_path):
    rows = [x for x in followup_rows() if (x["arm"], x["seed"]) != ("S-mlp-nosucc", 0)]
    r = built(tmp_path, rows)
    assert r["counting"] == [1, 2]
    assert r["three"] == {"evaluated": False} and r["two"] == {"evaluated": False}
    assert r["sentence"] is False and r["depends_on_seed0"] is False
    assert "three-seed: not evaluated (n < 3)" in fp.render_followup(r)
    assert "two-seed: not evaluated (n < 3)" in fp.render_followup(r)


def test_the_same_save_for_final_and_best_passes_f1(tmp_path):
    rows = followup_rows(variant=((60, 60), (60, 60), (60, 60)))
    assert built(tmp_path, rows)["three"]["f1"] == {"ok": [True, True, True], "pass": True}


def test_without_gpusim_rows_the_gap_is_empty(tmp_path):
    r = built(tmp_path, followup_rows(gpusim=False))
    assert r["gap"] == [] and len(r["rows"]) == 24 and r["three"]["evaluated"]
    assert not any(line.startswith("GAP") for line in fp.render_followup(r))


def test_a_row_from_the_old_span_is_refused(tmp_path):
    rows = followup_rows()
    rows[30]["lids"] = list(range(1430000, 1430150))
    with pytest.raises(ValueError, match="is not on 1440000-1440149"):
        built(tmp_path, rows)


def test_render_followup_lines(tmp_path):
    lines = fp.render_followup(built(tmp_path, followup_rows()))
    assert lines[0] == "FOLLOWUP span 1440000-1440149 (PyBullet unless marked)"
    assert lines[1] == ("ROW S-mlp-nosucc s0 final pybullet ckpt-074999 success=140/150 parked=0 collision=0 "
                        "other_timeout=10 gp=0.9667")
    assert lines[10] == ("ROW S-mlp s0 final pybullet ckpt-074999 success=5/150 parked=120 collision=0 "
                         "other_timeout=25 gp=0.8767")
    lo, hi = fp.wilson(390, 450)
    assert f"TOTAL S-mlp-nosucc final: 390/450 (95% {lo:.3f}-{hi:.3f}) per seed 140 130 120" in lines
    assert "CONTROL S-mlp final: 10 -> collapse repeated" in lines
    assert any(line.startswith("PAIRED S-mlp-nosucc minus P-gpu: -16 (95% ") for line in lines)
    assert ("three-seed F1 no collapse (final >= best_on_c - 15): PASS final [140, 130, 120] "
            "best_on_c [140, 140, 120]") in lines
    assert "three-seed F1 goal progress within 0.10 (supporting): [True, True, True]" in lines
    assert "three-seed F2 final policy works: PASS total 390" in lines
    assert "three-seed F3 within 0.10 of P-gpu (read with F2): PASS diff -16" in lines
    assert "two-seed F2 final policy works: PASS total 250" in lines
    assert "two-seed F3 within 0.10 of P-gpu (read with F2): PASS diff -20" in lines
    assert "SENTENCE no-late-collapse allowed: True" in lines
    assert "THREE-SEED VERDICT DEPENDS ON SEED 0: False" in lines
    assert sum(line.startswith("GAP ") for line in lines) == 12
    assert not any("PPO" in line or "removed" in line for line in lines)


def test_curves_come_from_the_rented_run_directories(tmp_path):
    for s in range(3):
        for i, gp in ((0, 0.5), (1, 0.92), (2, 0.93)):
            d = tmp_path / "runs" / f"rent-mlp-s{s}-nosucc" / f"ckpt-00{i}000"
            d.mkdir(parents=True)
            (d / "meta.json").write_text(json.dumps(
                {"cfg": {"n_envs": 4096}, "transitions": (i + 1) * 4096000, "wall_s": 10.0 * i}), encoding="utf-8")
            (d / "score.json").write_text(json.dumps({"gp_mean": gp}), encoding="utf-8")
    entries = [{"arm": "S-mlp-nosucc", "seed": s, "kind": "s", "root": "runs", "run": f"rent-mlp-s{s}-nosucc",
                "labels": "select"} for s in range(3)]
    entries.append({"arm": "P-gpu", "seed": 0, "kind": "ppo", "root": "runs", "run": "ppo-s0",
                    "labels": {"final": "x"}})
    (tmp_path / "list.json").write_text(json.dumps({"rows": entries}), encoding="utf-8")
    (tmp_path / "F.json").write_text(json.dumps({"rows": followup_rows()}), encoding="utf-8")
    r = fp.build_followup(tmp_path / "F.json", tmp_path / "runs", tmp_path / "list.json")
    assert [c["run"] for c in r["curves"]] == [f"rent-mlp-s{s}-nosucc" for s in range(3)]
    assert r["curves"][0]["crossed"] is True and r["curves"][0]["transitions"] == 2 * 4096000
    assert "CURVE rent-mlp-s0-nosucc 0.9: crossed transitions 8192000 wall_s 10.0" in fp.render_followup(r)


def test_main_followup_prints_and_writes(tmp_path, capsys):
    (tmp_path / "F.json").write_text(json.dumps({"rows": followup_rows()}), encoding="utf-8")
    assert fp.main(["--span", "followup", "--final", str(tmp_path / "F.json"),
                    "--out", str(tmp_path / "o" / "followup.json")]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "FOLLOWUP span 1440000-1440149 (PyBullet unless marked)"
    assert json.loads((tmp_path / "o" / "followup.json").read_text(encoding="utf-8"))["three"]["f2"]["total"] == 390
```

Append to `tests/test_sm_final_part2.py`:

```python
def test_the_final_span_needs_runs_and_select(tmp_path):
    with pytest.raises(ValueError, match="--span final needs --runs and --select"):
        fp.main(["--span", "final", "--final", str(tmp_path / "f.json")])
```

Delete from `fp.main` the Task 1 line that raises `--span followup is not built yet`.

- [ ] **Step 2: run, expect failures**

Run: `bash scripts/p12r/pytest.sh tests/test_sm_followup.py tests/test_sm_final_part2.py -q`
Expected: the Task 4 tests pass; the new tests FAIL with `AttributeError: ... 'build_followup'`.

- [ ] **Step 3: implement** `verdicts`, `build_followup`, `render_followup` and the `main` changes of Interfaces; add one docstring paragraph for `--span followup`.

- [ ] **Step 4: run, expect pass**

Run: `bash scripts/p12r/pytest.sh tests/test_sm_followup.py tests/test_sm_final_part2.py tests/test_sm_final_fly.py -q`
Expected: all pass.

- [ ] **Step 5: commit**

```bash
git add scripts/p12r/final_part2.py tests/test_sm_followup.py tests/test_sm_final_part2.py
git commit -m "Phase 12r: follow-up table and verdicts in final_part2.py"
```

---

### Task 6 (Claude): mutants, real-file check, gates, run sheet

- [ ] Update the source strings the mutant scripts match (`p2t17c_mutants.sh` lines 86 and 117; `p2t17d_mutants.sh` lines 126, 159, 164) and confirm every old mutant is still killed.
- [ ] New mutants, each must be killed: `FOLLOWUP_IDS` moved to 1430000 and to 1440001 (both scripts); `SPENT` emptied; the `SPENT` check moved below the first write; `check_rows` ignoring `lids`; each of the eight `list_targets` rules removed; `stamp_meta` returning without comparing; `F1_DROP` 16; F2/F3 thresholds ±1; parked `>` instead of `>=`; control bands 44/224; `S-mlp-nosucc` renamed `S-mlp` in the run list.
- [ ] Check the committed run list against the real job-63732 file: `list_targets`' label comparison run locally on `runs/phase12r/part2-small/final/FINAL.json` for the nine literal-label entries (no flight).
- [ ] Full suite (WSL, background), ruff ≤ 322, `python tools/port-guard.py` clean.
- [ ] Add "Follow-up final test (spec 14)" to `cluster-runsheet.md` with the lines below and the rules: never delete `FINAL-followup.json`; `ls $W/final14` shows nothing before the first flight; one commit for all PyBullet rows.
- [ ] Live smoke: none with real flights is possible before the test itself, because both named spans may be flown only once and there is no other course input. What stands in for it, recorded in part2-results.md as such: (a) the flight functions are unchanged from job 63732 (Global Constraints, checked by `git diff 5f4197c -- scripts/p12r/final_fly.py` showing no change in lines 109–181); (b) every refusal happens before the first flight and before any write, so a wrong path or label on the cluster ends the job with a `ValueError` and an untouched file; (c) the C flights of `select_part2.py` run first on the same partition and exercise the same `launch_gate.fly_course` on the rented saves.

## Flight time and the lines the user types

**Job 63732's wall time was not printed** (`fly_cpu.sbatch` prints no time). From file times it took at most about 28 minutes for 3600 flights on 24 workers (it was submitted after 16:10 and its output ended 16:38 on 2026-12-07). The exact figure is one line on the cluster: `sacct -j 63732 --format=JobID,Elapsed,State`. The follow-up job flies at most 3600 flights too (24 rows, minus copied saves), so the 4-hour limit of `fly_cpu.sbatch` is far above it.

After all three rented runs are unpacked under `$R` and the repo on the cluster is at the commit that passed Task 6 (in the repo directory; `R=/scratch/$USER/p12r/runs`, `W=/scratch/$USER/p12r`):

```bash
# C flights and the picks of 13.6 (3 jobs, 1000 flights each)
for s in 0 1 2; do sbatch --time=02:00:00 scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/select_part2.py --run $R/rent-mlp-s$s-nosucc --out $W/select/rent-mlp-s$s-nosucc.json; done

# must print "No such file or directory"
ls $W/final14

# 14.5 items 1-3 (PyBullet), one job
sbatch scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/final_fly.py --span followup --run-list scripts/p12r/followup-runs.json --reference $W/final/FINAL.json --commit $(git rev-parse HEAD) --runs $R --select $W/select --final $W/final14/FINAL-followup.json --sim pybullet --psim-train $W/psim/train --workers 24

# 14.5 item 4 (GPU simulator), after the job above ended with "FINAL pybullet rows 24/24"
sbatch scripts/p12r/hpc/gpu.sbatch scripts/p12r/final_fly.py --span followup --run-list scripts/p12r/followup-runs.json --reference $W/final/FINAL.json --commit $(git rev-parse HEAD) --runs $R --select $W/select --final $W/final14/FINAL-followup.json --sim gpusim --psim-train $W/psim/train

# table and verdicts
sbatch --time=00:10:00 scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/final_part2.py --span followup --final $W/final14/FINAL-followup.json --runs $R --run-list scripts/p12r/followup-runs.json --out $W/final14/followup.json
```

## Choices made here that the spec leaves open (items 1, 2 and 6 confirmed by the user 2026-12-08)

1. **Binomial interval = Wilson score interval** (spec 14.11 item 8 says "binomial 95 % interval" without a method).
2. **Course-paired difference:** per course, variant successes over its seeds minus P-gpu successes over its seeds; interval = 1.96 × sample standard deviation over the 150 courses × √150.
3. **Host type is read from `SLURM_JOB_PARTITION`** (`pc` when unset), so a job on another partition cannot add PyBullet rows. The GPU-simulator rows get their own stamp, because they must run on a GPU node.
4. **The commit is typed into the line** (`--commit $(git rev-parse HEAD)`), because git may not exist inside the container.
5. **A run that does not count** (14.11 item 5) is removed from `followup-runs.json` by a commit before the flights; the verdicts then print "not evaluated (n < 3)".
6. **`--span final` is refused by `final_fly.py` in code** (user's decision 2026-12-08): `SPENT = ("final",)`, no command-line way around it; the old tests empty it by monkeypatch. `final_part2.py --span final` still rebuilds the old table from the existing file.
7. **Two-seed control reading:** the spec gives control bands for 450 only, so the two-seed block reports no control band.
