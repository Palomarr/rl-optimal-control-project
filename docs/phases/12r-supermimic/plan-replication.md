# Phase 12r replication final test: flight-script and table changes — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** APPROVED by the user 2026-12-11 (after the adversarial review, commit 0dd9eea). EXECUTED 2026-12-10: Tasks 1–4 committed (ed8814c, 1dc5b83, aa974ef, 360b57a); Task 5 done up to the freeze commit (checks recorded in part2-results.md, "Replication scripts: checks before the test"). Owed: the push of the freeze commit to the fork on the user's yes, before any launch; then the launches and flights of the run sheets.

**Goal:** Let `final_fly.py` fly the 36 saves of spec 15.7 on courses 1450000–1450149 into one stamped file, and let `final_part2.py` turn that file into the table, the verdicts G1–G3, M1–M4, R1–R2, W1 and the cost rows of spec 15.8/15.16.

**Architecture:** A third named span `replication` joins `final` and `followup` in both scripts. `final_fly.py --span replication` reuses the follow-up path (run list, reference labels, stamp) with three additions: a per-arm rule table that fixes which run name, kind, root and label source each arm may have; a check of each S save's own `meta.json` against its arm; and more than one `--reference` file. `final_part2.py --span replication` reads the stamped file and the run list (plus, optionally, the run directories for the cost rows) and prints rows, totals, verdicts and the two "sentence allowed" lines. The paths of `--span final` and `--span followup` keep their behaviour and output.

**Tech Stack:** Python 3.12, pytest, standard library only in the new code.

**Spec:** `docs/phases/12r-supermimic/spec.md` section 15 (15.7–15.10, 15.16, 15.17). Branch `yikai-nosucc-replication`, base `f1bcf80`.

**Who does what:** Tasks 1–4 are delegated to local Qwen, one task per delegation; Claude reviews every diff. Tasks 0 and 5 stay on Claude (parking state, mutants, real-file check, gates, run sheet, freeze commit).

## Global Constraints

- The flight code is not touched: `fly_s`, `fly_ppo`, `_fly`, `flights`, `make_pool`, `score_s`, `score_ppo`, `check_stored`, `check_files`, `targets`, `stamp_meta` in `scripts/p12r/final_fly.py` stay byte-identical (spec 15.7: "nothing else changed").
- `list_targets(...)` called without `rules` behaves exactly as now; `verdicts(rows, rule)` called without `arm` behaves exactly as now; `build`, `render`, `build_followup`, `render_followup` are not edited.
- Span: `REPLICATION_IDS = tuple(range(1450000, 1450150))`, key `"replication"`. `SPENT` stays `("final",)`.
- Arm names, exact: `S-gru-nosucc`, `S-mlp-nosucc-clu`, `S-mlp-nosucc`, `S-mlp`, `S-gru`, `P-gpu`, `P-sim`.
- Thresholds, copied from spec 15.8/15.16/15.17 and no others: G1 final ≥ best-on-C − 15 for at least 2 of 3; G2 total ≥ 360 of 450 and each seed ≥ 100; G3 total ≥ P-gpu total − 45; M1 both runs final ≥ best-on-C − 15; M2 total ≥ 240 of 300 and each ≥ 100; M3 total ≥ P-gpu (seeds 1, 2) total − 30; M4 per seed |cluster − rented| ≤ 15; R1 = G2's numbers; R2 = G3's number; control bands ≤ 45 / 46–225 / > 225 (per arm, of 450); cluster-pair bands ≤ 30 / 31–150 / > 150 (of 300); W1 each cluster run crosses 0.90 in fewer than 2 461 696 transitions; sim-to-sim limit 0.05 (report only).
- Every refusal is a `ValueError` raised before any flight and before any write.
- Old test files are not edited, except the one line named in Task 1 Step 1.
- Tests run in WSL: `bash scripts/p12r/pytest.sh <args>`. Ruff baseline 322 (no new findings). Line length ≤ 120.
- Commits: one line, no trailers. Nothing is pushed by a task. Never `git add` `dreamnav/dream.py`, `tests/test_bptt.py` or `.claude/` (`git add` by exact path only).
- The scripts are loaded by file path in tests; no import between the two scripts.

## Review Focus

Each line is pinned by a test in the task named.

1. A run directory holds a save of another arm, variant or seed under the right name (a copied or mis-unpacked rented run) → refused before any flight (Task 1).
2. The two reference files disagree on a label → refused (Task 1).
3. The replication job is continued with another commit, or pointed at the follow-up file → refused, file unchanged (Task 1).
4. A run did not finish: stopped by a person or late → every criterion of its arm reads FAIL; node, provider, queue or budget → "not evaluated"; a run missing from the file with no `absent` entry, or listed absent but flown → the table tool stops (Task 2, Task 3).
5. `final_part2.py --span replication` before the GPU-simulator rows or the snapshot scores exist → table and verdicts print, the gap list is empty, cost rows read "not scored" (Task 3).
6. P-gpu seed 0 leaks into M3 (cluster arm has seeds 1 and 2 only) → pinned by a test where P-gpu seed 0 would flip the verdict (Task 2).

## File Structure

| File | Change |
|---|---|
| `scripts/p12r/final_fly.py` | `REPLICATION_IDS`, `LIST_SPANS`, `REPLICATION_RULES`; `list_targets(..., rules=None)`; `check_cfg`; `merge_refs`; `--reference` repeatable; `main` wiring |
| `scripts/p12r/replication-runs.json` | new: the 20 runs of spec 15.7 |
| `scripts/p12r/final_part2.py` | span constant; `verdicts(..., arm=)`; rule constants; `arm_state`, `m4`, `pair_reading`, `w1`, `cost_row`; `build_replication`, `render_replication`; `main` wiring |
| `tests/test_sm_replication_fly.py` | new |
| `tests/test_sm_replication.py` | new |
| `tests/test_sm_final_fly.py` | one line (`test_constants`) |
| `tests/test_p12r_cloud_sh.py` | command-equality test parametrised on the arm |
| `scripts/p12r/p15_mutants.sh` | Claude: mutants |
| `docs/phases/12r-supermimic/cloud-runsheet.md`, `cluster-runsheet.md` | Claude: replication sections |

---

### Task 0 (Claude): prepare the delegation

- [ ] `git status --short` shows only ` M dreamnav/dream.py`, ` M tests/test_bptt.py`, `?? .claude/`; HEAD is the plan-approval commit on `yikai-nosucc-replication`.
- [ ] Mount for Qwen only `scripts/p12r/`, `tests/`, `data/planned-ranges.json`, `dreamnav/` (read). `runs/` and `.claude/` are outside the mount for every delegation. Because `dreamnav/dream.py` and `tests/test_bptt.py` carry uncommitted edits, each Qwen diff is checked to touch neither file before it is applied.

---

### Task 1: `final_fly.py --span replication`

**Files:**
- Modify: `scripts/p12r/final_fly.py`
- Modify: `scripts/p12r/final_part2.py` (the span constant and a guard only; item 7 of Step 4)
- Create: `scripts/p12r/replication-runs.json`
- Create: `tests/test_sm_replication_fly.py`
- Modify: `tests/test_sm_final_fly.py` line 156 only

**Interfaces (produced):**
- `REPLICATION_IDS`, `SPANS["replication"]`, `LIST_SPANS = ("followup", "replication")`
- `REPLICATION_RULES: dict[str, dict]` (literal below)
- `merge_refs(row_lists) -> list` — the rows of several reference files as one list
- `list_targets(run_list, runs, select_dir, psim_train, reference_rows, rules=None) -> list`
- `check_cfg(out, rules) -> list`

- [ ] **Step 1: tests.** In `tests/test_sm_final_fly.py` replace line 156 by

```python
    assert ff.SPANS == {"final": ff.FINAL_IDS, "followup": ff.FOLLOWUP_IDS, "replication": ff.REPLICATION_IDS}
```

Create `tests/test_sm_replication_fly.py`:

```python
import importlib.util
import json
from pathlib import Path

import pytest

P12R = Path(__file__).resolve().parents[1] / "scripts" / "p12r"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, P12R / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ff = _module("final_fly")
TWO = (1450000, 1450001)
LAST = "ckpt-074999"
SELECT = {"final": LAST, "best_on_c": "ckpt-004000", "median_of_last3": "ckpt-068000"}
CFG = {"S-gru-nosucc": ("gru", True), "S-mlp-nosucc-clu": ("mlp", True), "S-mlp-nosucc": ("mlp", True),
       "S-mlp": ("mlp", False), "S-gru": ("gru", False)}
RULES = {
    "S-gru-nosucc": {"run": "rent-gru-s{seed}-nosucc", "kind": "s", "root": "runs", "select": True,
                     "cfg": ("gru", True)},
    "S-mlp-nosucc-clu": {"run": "clu-mlp-s{seed}-nosucc", "kind": "s", "root": "runs", "select": True,
                         "cfg": ("mlp", True)},
    "S-mlp-nosucc": {"run": "rent-mlp-s{seed}-nosucc", "kind": "s", "root": "runs", "select": False,
                     "cfg": ("mlp", True)},
    "S-mlp": {"run": "mlp-s{seed}", "kind": "s", "root": "runs", "select": False, "cfg": ("mlp", False)},
    "S-gru": {"run": "gru-s{seed}", "kind": "s", "root": "runs", "select": False, "cfg": ("gru", False)},
    "P-gpu": {"run": "ppo-s{seed}", "kind": "ppo", "root": "runs", "select": False, "cfg": None},
    "P-sim": {"run": "psim-s{seed}", "kind": "ppo", "root": "psim", "select": False, "cfg": None},
}


def committed():
    return json.loads((P12R / "replication-runs.json").read_text(encoding="utf-8"))


def _e(arm, seed, run, labels="select", kind="s", root="runs"):
    return {"arm": arm, "seed": seed, "kind": kind, "root": root, "run": run, "labels": labels}


def full():
    """The 20 runs of spec 15.7 as a literal, so that an `absent` commit to the file changes one test only."""
    best = {0: "ckpt-008000", 1: "ckpt-012000", 2: "ckpt-004000"}
    return {"rows": (
        [_e("S-gru-nosucc", s, f"rent-gru-s{s}-nosucc") for s in (0, 1, 2)]
        + [_e("S-mlp-nosucc-clu", s, f"clu-mlp-s{s}-nosucc") for s in (1, 2)]
        + [_e("S-mlp-nosucc", s, f"rent-mlp-s{s}-nosucc",
              {"final": "ckpt-074999", "best_on_c": best[s], "median_of_last3": "ckpt-068000"}) for s in (0, 1, 2)]
        + [_e("S-mlp", s, f"mlp-s{s}", {"final": "ckpt-074999"}) for s in (0, 1, 2)]
        + [_e("S-gru", s, f"gru-s{s}", {"final": "ckpt-074999"}) for s in (0, 1, 2)]
        + [_e("P-gpu", s, f"ppo-s{s}", {"final": "ckpt-000307200000"}, kind="ppo") for s in (0, 1, 2)]
        + [_e("P-sim", s, f"psim-s{s}", {"final": "ckpt-final"}, kind="ppo", root="psim") for s in (0, 1, 2)])}


def meta(arm, seed):
    name, nosucc = CFG[arm]
    cfg = {"arm": name, "seed": seed, "actor_hidden": [8], "dtype": "float32"}
    if nosucc:
        cfg["no_success_term"] = True
    elif seed == 2:
        cfg["no_success_term"] = False            # key present and false: still a main-run save
    return {"cfg": cfg}


def make_tree(root, entries, same_best=()):
    """Every save of the entries on disk, the select files, and the two reference files.

    A run named in same_best gets best_on_c == final. Returns (ref1 path, ref2 path)."""
    ref1, ref2 = [], []
    for e in entries:
        labels = e["labels"]
        if labels == "select":
            labels = dict(SELECT, best_on_c=LAST) if e["run"] in same_best else dict(SELECT)
            (root / "select").mkdir(parents=True, exist_ok=True)
            (root / "select" / f"{e['run']}.json").write_text(json.dumps(labels), encoding="utf-8")
        else:
            rows = [{"arm": e["arm"], "seed": e["seed"], "pick": p, "sim": "pybullet", "label": v}
                    for p, v in labels.items()]
            if e["arm"] in ("S-mlp-nosucc", "P-gpu"):
                ref2 += rows
            if e["arm"] != "S-mlp-nosucc":
                ref1 += rows
        base = root / ("runs" if e["root"] == "runs" else "psim") / e["run"]
        for label in set(labels.values()):
            d = base / label
            d.mkdir(parents=True, exist_ok=True)
            if e["kind"] == "s":
                (d / "actor.pt").write_bytes(b"")
                (d / "meta.json").write_text(json.dumps(meta(e["arm"], e["seed"])), encoding="utf-8")
            else:
                (d / "ppo.zip").write_bytes(b"")
                (d / "vecnormalize.pkl").write_bytes(b"")
    out = []
    for name, rows in (("FINAL.json", ref1), ("FINAL-followup.json", ref2)):
        (root / name).write_text(json.dumps({"rows": rows}), encoding="utf-8")
        out.append(root / name)
    return out


def listed(root, entries, refs):
    rows = ff.merge_refs([json.loads(Path(r).read_text(encoding="utf-8"))["rows"] for r in refs])
    return ff.list_targets({"rows": entries}, root / "runs", root / "select", root / "psim", rows,
                           rules=ff.REPLICATION_RULES)


def argv(root, sim, refs, *, span="replication", commit="abc123", final=None, drop=()):
    (root / "list.json").write_text(json.dumps(full()), encoding="utf-8")
    pairs = [("--runs", root / "runs"), ("--select", root / "select"), ("--psim-train", root / "psim"),
             ("--final", final or root / "o" / "FINAL-replication.json"), ("--sim", sim), ("--workers", 1),
             ("--span", span), ("--run-list", root / "list.json"), ("--commit", commit)]
    pairs += [("--reference", r) for r in refs]
    return [str(x) for k, v in pairs if k not in drop for x in (k, v)]


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def flights(kind, ckpt_dir, lids, workers):
        calls.append((kind, ckpt_dir))
        return [{"gp": 0.5, "outcome": "success"} for _ in lids]

    def score(ckpt_dir, pool, device):
        calls.append(("gpusim", ckpt_dir))
        return {"gp": [0.5] * len(pool), "outcome": ["success"] * len(pool)}

    monkeypatch.setattr(ff, "flights", flights)
    monkeypatch.setattr(ff, "make_pool", lambda lids: list(lids))
    monkeypatch.setattr(ff, "score_s", score)
    monkeypatch.setattr(ff, "score_ppo", score)
    monkeypatch.delenv("SLURM_JOB_PARTITION", raising=False)
    return calls


@pytest.fixture
def two(monkeypatch):
    monkeypatch.setitem(ff.SPANS, "replication", TWO)


def stored(root):
    return json.loads((root / "o" / "FINAL-replication.json").read_text(encoding="utf-8"))


def test_constants():
    assert ff.REPLICATION_IDS == tuple(range(1450000, 1450150)) and len(ff.REPLICATION_IDS) == 150
    assert ff.SPANS["replication"] is ff.REPLICATION_IDS
    assert ff.LIST_SPANS == ("followup", "replication")
    assert ff.SPENT == ("final",)
    assert ff.REPLICATION_RULES == RULES
    planned = {r["name"]: (r["first"], r["last"]) for r in json.loads(
        (P12R.parents[1] / "data" / "planned-ranges.json").read_text(encoding="utf-8"))}
    assert (ff.REPLICATION_IDS[0], ff.REPLICATION_IDS[-1]) == planned["phase 12r replication final test"]


def test_the_committed_run_list_is_the_20_runs_of_spec_15_7(tmp_path):
    entries = committed()["rows"]
    assert [(e["arm"], e["seed"]) for e in entries] == (
        [("S-gru-nosucc", s) for s in (0, 1, 2)] + [("S-mlp-nosucc-clu", s) for s in (1, 2)]
        + [(a, s) for a in ("S-mlp-nosucc", "S-mlp", "S-gru", "P-gpu", "P-sim") for s in (0, 1, 2)])
    assert committed().get("absent", []) == []
    assert entries == full()["rows"]
    got = listed(tmp_path, entries, make_tree(tmp_path, entries))
    assert len(got) == 36 and sum(t["pick"] == "final" for t in got) == 20
    assert all(t["label"] == LAST for t in got if t["pick"] == "final" and t["kind"] == "s")
    assert [t["pick"] for t in got[:3]] == ["final", "best_on_c", "median_of_last3"]
    rented = {(t["seed"], t["pick"]): t["label"] for t in got if t["arm"] == "S-mlp-nosucc"}
    assert rented == {(0, "final"): LAST, (0, "best_on_c"): "ckpt-008000", (0, "median_of_last3"): "ckpt-068000",
                      (1, "final"): LAST, (1, "best_on_c"): "ckpt-012000", (1, "median_of_last3"): "ckpt-068000",
                      (2, "final"): LAST, (2, "best_on_c"): "ckpt-004000", (2, "median_of_last3"): "ckpt-068000"}


def test_without_rules_the_new_arms_are_refused(tmp_path):
    entries = full()["rows"]
    refs = make_tree(tmp_path, entries)
    rows = ff.merge_refs([json.loads(r.read_text(encoding="utf-8"))["rows"] for r in refs])
    with pytest.raises(ValueError, match="unknown arm/kind/root"):
        ff.list_targets({"rows": entries}, tmp_path / "runs", tmp_path / "select", tmp_path / "psim", rows)


def edit(entries, i, **change):
    out = [dict(e) for e in entries]
    out[i].update(change)
    return out


@pytest.mark.parametrize("i, change, message", [
    (0, {"run": "rent-mlp-s0-nosucc"}, "must be run rent-gru-s0-nosucc"),      # the wrong arm's run
    (0, {"seed": 1}, "must be run rent-gru-s1-nosucc"),                        # run of another seed
    (3, {"run": "rent-mlp-s1-nosucc"}, "must be run clu-mlp-s1-nosucc"),       # rented run as the cluster arm
    (5, {"run": "clu-mlp-s0-nosucc"}, "must be run rent-mlp-s0-nosucc"),
    (0, {"kind": "ppo"}, "must be run"),
    (17, {"root": "runs"}, "must be run psim-s0"),
    (0, {"labels": {"final": LAST}}, "labels must be 'select' or literal"),
    (5, {"labels": "select"}, "labels must be 'select' or literal"),
    (8, {"labels": "select"}, "labels must be 'select' or literal"),
    (0, {"arm": "S-foo"}, "unknown arm/kind/root"),
    (8, {"labels": {"final": "ckpt-074000"}}, "the reference flew ckpt-074999"),
])
def test_a_bad_run_list_stops_the_tool(tmp_path, i, change, message):
    entries = full()["rows"]
    refs = make_tree(tmp_path, entries)
    with pytest.raises(ValueError, match=f"run list: .*{message}"):
        listed(tmp_path, edit(entries, i, **change), refs)


@pytest.mark.parametrize("run, label, arm, seed", [
    ("rent-gru-s0-nosucc", LAST, "S-mlp-nosucc", 0),      # an mlp save under the gru run name
    ("rent-gru-s0-nosucc", "ckpt-004000", "S-gru", 0),    # the variant switch is off
    ("rent-gru-s0-nosucc", LAST, "S-gru-nosucc", 1),      # another seed
    ("clu-mlp-s1-nosucc", LAST, "S-mlp", 1),
    ("mlp-s2", LAST, "S-mlp-nosucc", 2),                  # a control that is really a variant run
    ("gru-s0", LAST, "S-mlp", 0),
])
def test_a_save_of_another_arm_variant_or_seed_stops_the_tool(tmp_path, run, label, arm, seed):
    entries = full()["rows"]
    refs = make_tree(tmp_path, entries)
    (tmp_path / "runs" / run / label / "meta.json").write_text(json.dumps(meta(arm, seed)), encoding="utf-8")
    with pytest.raises(ValueError, match="run list: .*is a save of arm"):
        listed(tmp_path, entries, refs)


def test_reference_files_that_disagree_stop_the_tool(tmp_path):
    entries = full()["rows"]
    ref1, ref2 = make_tree(tmp_path, entries)
    rows = json.loads(ref2.read_text(encoding="utf-8"))["rows"]
    next(r for r in rows if r["arm"] == "P-gpu" and r["seed"] == 0)["label"] = "ckpt-000000000001"
    ref2.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    with pytest.raises(ValueError, match="reference files disagree"):
        listed(tmp_path, entries, [ref1, ref2])


def test_a_label_only_in_the_second_reference_file_is_found(tmp_path):
    entries = full()["rows"]
    ref1, ref2 = make_tree(tmp_path, entries)
    with pytest.raises(ValueError, match="run list: S-mlp-nosucc s0 final is not in the reference file"):
        listed(tmp_path, entries, [ref1])
    assert len(listed(tmp_path, entries, [ref1, ref2])) == 36


def test_replication_flies_36_then_20_rows(tmp_path, fake, two):
    refs = make_tree(tmp_path, full()["rows"], same_best=("clu-mlp-s1-nosucc",))
    assert ff.main(argv(tmp_path, "pybullet", refs)) == 0
    data = stored(tmp_path)
    assert data["meta"] == {"span": "replication", "pybullet": {"commit": "abc123", "workers": 1, "host": "pc"}}
    assert len(data["rows"]) == 36 and len(fake) == 35          # one copied save
    assert all(r["lids"] == list(TWO) and r["sim"] == "pybullet" for r in data["rows"])
    assert {r["arm"] for r in data["rows"]} == set(RULES)
    assert ff.main(argv(tmp_path, "gpusim", refs)) == 0
    data = stored(tmp_path)
    assert len(data["rows"]) == 56 and data["meta"]["gpusim"] == {"commit": "abc123", "host": "pc"}
    assert all(r["pick"] == "final" for r in data["rows"] if r["sim"] == "gpusim")
    n = len(fake)
    assert ff.main(argv(tmp_path, "pybullet", refs)) == 0 and len(fake) == n      # nothing flown twice


def test_the_real_span_is_1450000_to_1450149(tmp_path, fake):
    refs = make_tree(tmp_path, full()["rows"])
    ff.main(argv(tmp_path, "pybullet", refs))
    assert all(r["lids"] == list(range(1450000, 1450150)) for r in stored(tmp_path)["rows"])


def test_gpusim_before_all_pybullet_rows_is_refused(tmp_path, fake, two):
    refs = make_tree(tmp_path, full()["rows"])
    with pytest.raises(ValueError, match="36 of 36 PyBullet rows are missing"):
        ff.main(argv(tmp_path, "gpusim", refs))
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("drop", ["--run-list", "--reference", "--commit"])
def test_replication_needs_its_three_inputs(tmp_path, fake, two, drop):
    refs = make_tree(tmp_path, full()["rows"])
    with pytest.raises(ValueError, match="--span replication needs --run-list, --reference and --commit"):
        ff.main(argv(tmp_path, "pybullet", refs, drop=(drop,)))


def test_a_second_commit_cannot_add_rows(tmp_path, fake, two):
    refs = make_tree(tmp_path, full()["rows"])
    ff.main(argv(tmp_path, "pybullet", refs))
    before = (tmp_path / "o" / "FINAL-replication.json").read_bytes()
    with pytest.raises(ValueError, match="pybullet rows were flown with"):
        ff.main(argv(tmp_path, "pybullet", refs, commit="def456"))
    assert (tmp_path / "o" / "FINAL-replication.json").read_bytes() == before


def test_a_followup_file_is_not_continued_by_replication(tmp_path, fake, two):
    refs = make_tree(tmp_path, full()["rows"])
    other = tmp_path / "FINAL-followup-stamped.json"
    other.write_text(json.dumps({"meta": {"span": "followup"}, "rows": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="the file is of span followup"):
        ff.main(argv(tmp_path, "pybullet", refs, final=other))
    assert fake == []


def test_a_replication_file_is_not_continued_by_another_span(tmp_path, fake, two, monkeypatch):
    refs = make_tree(tmp_path, full()["rows"])
    ff.main(argv(tmp_path, "pybullet", refs))
    with pytest.raises(ValueError, match="the file is of span replication"):
        ff.stamp_meta(stored(tmp_path)["meta"], True, "followup", "pybullet", {})
    monkeypatch.setattr(ff, "SPENT", ())
    monkeypatch.setattr(ff, "targets", lambda *a, **k: [])
    final = ["--runs", "r", "--select", "s", "--sim", "pybullet", "--span", "final",
             "--final", str(tmp_path / "o" / "FINAL-replication.json")]
    with pytest.raises(ValueError, match="the file is of span replication"):
        ff.main(final)


def test_a_stored_row_on_other_courses_stops_the_tool(tmp_path, fake, two):
    refs = make_tree(tmp_path, full()["rows"])
    ff.main(argv(tmp_path, "pybullet", refs))
    path = tmp_path / "o" / "FINAL-replication.json"
    data = stored(tmp_path)
    data["rows"][0]["lids"] = [1440000, 1440001]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="was flown on other courses"):
        ff.main(argv(tmp_path, "pybullet", refs))


def test_rows_without_a_stamp_are_refused(tmp_path, fake, two):
    refs = make_tree(tmp_path, full()["rows"])
    ff.main(argv(tmp_path, "pybullet", refs))
    path = tmp_path / "o" / "FINAL-replication.json"
    path.write_text(json.dumps({"rows": stored(tmp_path)["rows"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="the file holds rows without a stamp"):
        ff.main(argv(tmp_path, "pybullet", refs))
```

- [ ] **Step 2:** `bash scripts/p12r/pytest.sh tests/test_sm_replication_fly.py tests/test_sm_final_fly.py -q` → the new file fails at collection or in every test (no `REPLICATION_IDS`, no run list); `test_constants` of the old file fails.

- [ ] **Step 3: create `scripts/p12r/replication-runs.json`** with exactly this content:

```json
{"rows": [
 {"arm": "S-gru-nosucc", "seed": 0, "kind": "s", "root": "runs", "run": "rent-gru-s0-nosucc", "labels": "select"},
 {"arm": "S-gru-nosucc", "seed": 1, "kind": "s", "root": "runs", "run": "rent-gru-s1-nosucc", "labels": "select"},
 {"arm": "S-gru-nosucc", "seed": 2, "kind": "s", "root": "runs", "run": "rent-gru-s2-nosucc", "labels": "select"},
 {"arm": "S-mlp-nosucc-clu", "seed": 1, "kind": "s", "root": "runs", "run": "clu-mlp-s1-nosucc", "labels": "select"},
 {"arm": "S-mlp-nosucc-clu", "seed": 2, "kind": "s", "root": "runs", "run": "clu-mlp-s2-nosucc", "labels": "select"},
 {"arm": "S-mlp-nosucc", "seed": 0, "kind": "s", "root": "runs", "run": "rent-mlp-s0-nosucc",
  "labels": {"final": "ckpt-074999", "best_on_c": "ckpt-008000", "median_of_last3": "ckpt-068000"}},
 {"arm": "S-mlp-nosucc", "seed": 1, "kind": "s", "root": "runs", "run": "rent-mlp-s1-nosucc",
  "labels": {"final": "ckpt-074999", "best_on_c": "ckpt-012000", "median_of_last3": "ckpt-068000"}},
 {"arm": "S-mlp-nosucc", "seed": 2, "kind": "s", "root": "runs", "run": "rent-mlp-s2-nosucc",
  "labels": {"final": "ckpt-074999", "best_on_c": "ckpt-004000", "median_of_last3": "ckpt-068000"}},
 {"arm": "S-mlp", "seed": 0, "kind": "s", "root": "runs", "run": "mlp-s0", "labels": {"final": "ckpt-074999"}},
 {"arm": "S-mlp", "seed": 1, "kind": "s", "root": "runs", "run": "mlp-s1", "labels": {"final": "ckpt-074999"}},
 {"arm": "S-mlp", "seed": 2, "kind": "s", "root": "runs", "run": "mlp-s2", "labels": {"final": "ckpt-074999"}},
 {"arm": "S-gru", "seed": 0, "kind": "s", "root": "runs", "run": "gru-s0", "labels": {"final": "ckpt-074999"}},
 {"arm": "S-gru", "seed": 1, "kind": "s", "root": "runs", "run": "gru-s1", "labels": {"final": "ckpt-074999"}},
 {"arm": "S-gru", "seed": 2, "kind": "s", "root": "runs", "run": "gru-s2", "labels": {"final": "ckpt-074999"}},
 {"arm": "P-gpu", "seed": 0, "kind": "ppo", "root": "runs", "run": "ppo-s0", "labels": {"final": "ckpt-000307200000"}},
 {"arm": "P-gpu", "seed": 1, "kind": "ppo", "root": "runs", "run": "ppo-s1", "labels": {"final": "ckpt-000307200000"}},
 {"arm": "P-gpu", "seed": 2, "kind": "ppo", "root": "runs", "run": "ppo-s2", "labels": {"final": "ckpt-000307200000"}},
 {"arm": "P-sim", "seed": 0, "kind": "ppo", "root": "psim", "run": "psim-s0", "labels": {"final": "ckpt-final"}},
 {"arm": "P-sim", "seed": 1, "kind": "ppo", "root": "psim", "run": "psim-s1", "labels": {"final": "ckpt-final"}},
 {"arm": "P-sim", "seed": 2, "kind": "ppo", "root": "psim", "run": "psim-s2", "labels": {"final": "ckpt-final"}}
]}
```

- [ ] **Step 4: implement in `scripts/p12r/final_fly.py`.** Edit only what is listed.

1. Constants after `FOLLOWUP_IDS`: `REPLICATION_IDS = tuple(range(1450000, 1450150))  # spec 15.6`; add `"replication": REPLICATION_IDS` to `SPANS`; `LIST_SPANS = ("followup", "replication")`; `REPLICATION_RULES` = the dict `RULES` of the test file, verbatim.
2. `merge_refs(row_lists) -> list`: walks the lists in order; key `(arm, seed, pick, sim)`; the first row of a key is kept; a later row with the same key and another `label` raises `ValueError(f"reference files disagree on {key}: {first_label} and {label}")`; a later row with the same label is dropped.
3. `list_targets(run_list, runs, select_dir, psim_train, reference_rows, rules=None)`. With `rules is None` every line runs as now. With rules, per entry, in this order:
   - the key-set check stays;
   - the unknown check becomes `e["arm"] not in rules or e["kind"] not in FILES or e["root"] not in ROOTS` (same message);
   - the "appears twice" check stays;
   - new: `rule = rules[e["arm"]]`, `want = rule["run"].format(seed=e["seed"])`; if `e["run"] != want or e["kind"] != rule["kind"] or e["root"] != rule["root"]`: `ValueError(f"run list: {e['arm']} s{e['seed']} must be run {want}, kind {rule['kind']}, root {rule['root']}")`;
   - the select/literal check becomes `(labels == "select") != rule["select"]` (same message);
   - the rest of the loop is unchanged;
   - the return becomes `check_cfg(check_files(out), rules)`.
   The top-level key `absent` of the run-list file is not read by this script.
4. `check_cfg(out, rules) -> list`: for each target whose `rules[t["arm"]]["cfg"]` is not `None`: `cfg = _read(Path(t["dir"]) / "meta.json")["cfg"]`; `got = (cfg["arm"], bool(cfg.get("no_success_term", False)))`; if `got != rules[t["arm"]]["cfg"] or cfg["seed"] != t["seed"]`: `ValueError(f"run list: {t['arm']} s{t['seed']} {t['pick']}: {t['dir']} is a save of arm {cfg['arm']} seed {cfg['seed']} no_success_term {got[1]}")`. Returns `out`.
5. `main`:
   - `--reference` becomes `action="append", default=[]` (help: "a FINAL.json the run-list labels were committed with; may be given more than once");
   - every `a.span == "followup"` becomes `a.span in LIST_SPANS`; the two messages become `f"--span {a.span} needs --run-list, --reference and --commit"` and `"--run-list, --reference and --commit go with --span followup or replication"`;
   - the `list_targets` call becomes `list_targets(_read(a.run_list), a.runs, a.select, a.psim_train, merge_refs([_read(r)["rows"] for r in a.reference]), rules=REPLICATION_RULES if a.span == "replication" else None)`;
   - the stamped-file branch becomes: `if a.span not in LIST_SPANS: raise ValueError(f"the file is of span {data['meta']['span']}")`; a stamped file of the other listed span is refused by the unchanged `stamp_meta`;
   - the `_write` condition becomes `a.span in LIST_SPANS`.
6. Module docstring: one paragraph for `--span replication` (span, rules table, repeatable `--reference`, 36 + 20 rows).
7. In `scripts/p12r/final_part2.py` (the old `test_constants` compares the two scripts' `SPANS`): `REPLICATION_IDS = tuple(range(1450000, 1450150))  # spec 15.6` after `FOLLOWUP_IDS`, `"replication": REPLICATION_IDS` added to `SPANS`, and in `main`, before the `if a.span == "final"` line: `if a.span == "replication": raise ValueError("--span replication: not built yet")` (replaced in Task 3). Nothing else in that file.

- [ ] **Step 5:** `bash scripts/p12r/pytest.sh tests/test_sm_replication_fly.py tests/test_sm_final_fly.py tests/test_sm_followup.py tests/test_sm_final_part2.py -q` → all pass.
- [ ] **Step 6:** `git add scripts/p12r/final_fly.py scripts/p12r/final_part2.py scripts/p12r/replication-runs.json tests/test_sm_replication_fly.py tests/test_sm_final_fly.py && git commit -m "final_fly.py: --span replication with per-arm run rules and save checks"`

**Acceptance (Claude, on the diff):** `git diff f1bcf80 -- scripts/p12r/final_fly.py` shows no changed line inside `targets`, `check_files`, `check_stored`, `fly_s`, `fly_ppo`, `_fly`, `flights`, `make_pool`, `score_s`, `score_ppo`, `stamp_meta`; `tests/test_sm_final_fly.py` differs in one line.

---

### Task 2: verdict rules and pure functions in `final_part2.py`

**Files:**
- Modify: `scripts/p12r/final_part2.py`
- Create: `tests/test_sm_replication.py`

**Interfaces (produced):**
- `REPLICATION_IDS`, `SPANS["replication"]`
- `G`, `M`, `R` (rule dicts with keys `arm, seeds, f1_need, f2_total, f2_seed, f3_margin`), `M4_DIFF = 15`, `PAIR_BANDS = (30, 150)`, `PGPU_MEDIAN_090 = 2_461_696`, `WHY_FAIL = ("stopped", "late")`, `WHY_SKIP = ("node", "provider", "queue", "budget")`
- `verdicts(rows, rule, arm="S-mlp-nosucc") -> dict`
- `arm_state(seeds, present, absent) -> str`
- `m4(clu, rented) -> {"diffs": list[int], "pass": bool}`
- `pair_reading(total) -> str`
- `w1(hits) -> {"ok": list[bool], "pass": bool}`

- [ ] **Step 1: tests.** Create `tests/test_sm_replication.py`:

```python
import importlib.util
import json
from pathlib import Path

import pytest

P12R = Path(__file__).resolve().parents[1] / "scripts" / "p12r"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, P12R / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fp = _module("final_part2")
LIDS = list(range(1450000, 1450150))
NEW = ("S-gru-nosucc", "S-mlp-nosucc-clu")
PICKED = (*NEW, "S-mlp-nosucc")
FIN = {"S-gru-nosucc": {0: 140, 1: 141, 2: 142}, "S-mlp-nosucc-clu": {1: 145, 2: 146},
       "S-mlp-nosucc": {0: 147, 1: 146, 2: 147}, "S-mlp": {0: 3, 1: 3, 2: 3}, "S-gru": {0: 5, 1: 5, 2: 5},
       "P-gpu": {0: 138, 1: 139, 2: 139}, "P-sim": {0: 139, 1: 139, 2: 139}}


def row(arm, seed, pick, k, sim="pybullet", lids=LIDS):
    n = len(lids)
    return {"arm": arm, "seed": seed, "pick": pick, "sim": sim, "label": f"{pick}-save", "lids": list(lids),
            "outcomes": ["success"] * k + ["collision"] * (n - k), "gps": [1.0] * k + [0.2] * (n - k),
            "gp": (k + 0.2 * (n - k)) / n}


def table(fin=None, best=None, gpusim=True):
    """FINAL rows of the whole test. fin/best = {arm: {seed: successes}} overrides; best defaults to final."""
    fin = {**FIN, **(fin or {})}
    rows = []
    for arm, per in fin.items():
        for seed, k in per.items():
            rows.append(row(arm, seed, "final", k))
            if arm in PICKED:
                rows.append(row(arm, seed, "best_on_c", (best or {}).get(arm, per)[seed]))
                rows.append(row(arm, seed, "median_of_last3", k))
            if gpusim:
                rows.append(row(arm, seed, "final", k, sim="gpusim"))
    return rows


def test_constants():
    assert fp.REPLICATION_IDS == tuple(range(1450000, 1450150))
    assert fp.SPANS == {"final": fp.FINAL_IDS, "followup": fp.FOLLOWUP_IDS, "replication": fp.REPLICATION_IDS}
    assert fp.G == {"arm": "S-gru-nosucc", "seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100,
                    "f3_margin": 45}
    assert fp.M == {"arm": "S-mlp-nosucc-clu", "seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 100,
                    "f3_margin": 30}
    assert fp.R == {"arm": "S-mlp-nosucc", "seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100,
                    "f3_margin": 45}
    assert fp.M4_DIFF == 15 and fp.PAIR_BANDS == (30, 150) and fp.PGPU_MEDIAN_090 == 2_461_696
    assert fp.WHY_FAIL == ("stopped", "late") and fp.WHY_SKIP == ("node", "provider", "queue", "budget")
    assert fp.THREE["f2_total"] == 360 and fp.TWO["seeds"] == (1, 2)      # the follow-up rules are untouched


@pytest.mark.parametrize("fin, f2", [({0: 120, 1: 120, 2: 120}, True), ({0: 120, 1: 120, 2: 119}, False),
                                     ({0: 150, 1: 150, 2: 99}, False), ({0: 150, 1: 110, 2: 100}, True)])
def test_g2_is_360_of_450_and_each_seed_100(fin, f2):
    v = fp.verdicts(table({"S-gru-nosucc": fin}), fp.G, "S-gru-nosucc")
    assert v["f2"]["pass"] is f2 and v["final"] == [fin[0], fin[1], fin[2]]


@pytest.mark.parametrize("pgpu, f3", [({0: 135, 1: 135, 2: 135}, True), ({0: 136, 1: 135, 2: 135}, False)])
def test_g3_margin_is_45(pgpu, f3):
    v = fp.verdicts(table({"S-gru-nosucc": {0: 120, 1: 120, 2: 120}, "P-gpu": pgpu}), fp.G, "S-gru-nosucc")
    assert v["f3"]["pass"] is f3 and v["f3"]["diff"] == 360 - sum(pgpu.values())


@pytest.mark.parametrize("best, f1", [({0: 150, 1: 150, 2: 142}, False), ({0: 150, 1: 141, 2: 142}, True)])
def test_g1_needs_two_of_three_within_15(best, f1):
    # drops of 16 fail, 7 and 0 pass: one of three is a FAIL, two of three a PASS
    fin = {0: 134, 1: 134, 2: 142}
    v = fp.verdicts(table({"S-gru-nosucc": fin}, best={"S-gru-nosucc": best}), fp.G, "S-gru-nosucc")
    assert v["f1"]["ok"] == [fin[s] >= best[s] - 15 for s in (0, 1, 2)] and v["f1"]["pass"] is f1


@pytest.mark.parametrize("fin, pgpu0, f2, f3", [
    ({1: 120, 2: 120}, 150, True, True),       # 240 vs P-gpu s1+s2 = 270: margin 30 exactly
    ({1: 120, 2: 119}, 0, False, False),
    ({1: 141, 2: 99}, 0, False, True),
])
def test_m2_m3_use_seeds_1_and_2_only(fin, pgpu0, f2, f3):
    rows = table({"S-mlp-nosucc-clu": fin, "P-gpu": {0: pgpu0, 1: 135, 2: 135}})
    v = fp.verdicts(rows, fp.M, "S-mlp-nosucc-clu")
    assert (v["f2"]["pass"], v["f3"]["pass"]) == (f2, f3) and v["pgpu"] == [135, 135] and v["seeds"] == [1, 2]


def test_m1_needs_both_runs():
    rows = table({"S-mlp-nosucc-clu": {1: 130, 2: 130}}, best={"S-mlp-nosucc-clu": {1: 145, 2: 146}})
    v = fp.verdicts(rows, fp.M, "S-mlp-nosucc-clu")
    assert v["f1"]["ok"] == [True, False] and v["f1"]["pass"] is False


def test_verdicts_default_arm_is_the_followup_arm():
    assert fp.verdicts(table(), fp.THREE)["final"] == [147, 146, 147]


def test_m4_is_at_most_15_per_seed():
    assert fp.m4([145, 146], [130, 147]) == {"diffs": [15, -1], "pass": True}
    assert fp.m4([145, 146], [129, 147]) == {"diffs": [16, -1], "pass": False}
    assert fp.m4([130, 146], [146, 147])["pass"] is False


@pytest.mark.parametrize("total, word", [(0, "collapse repeated"), (30, "collapse repeated"),
                                         (31, "collapse partly repeated"), (150, "collapse partly repeated"),
                                         (151, "not interpretable")])
def test_pair_reading_bands(total, word):
    assert fp.pair_reading(total) == word


def test_w1_is_strictly_below_the_pgpu_median():
    hit = {"crossed": True, "index": 3, "transitions": 2_461_695, "wall_s": 1.0}
    assert fp.w1([hit, hit]) == {"ok": [True, True], "pass": True}
    assert fp.w1([hit, {**hit, "transitions": 2_461_696}]) == {"ok": [True, False], "pass": False}
    assert fp.w1([hit, {**hit, "crossed": False, "transitions": 100}])["pass"] is False


@pytest.mark.parametrize("present, absent, want", [
    ({0, 1, 2}, [], "evaluated"),
    ({0, 1}, [{"seed": 2, "why": "stopped"}], "fail"),
    ({0, 1}, [{"seed": 2, "why": "late"}], "fail"),
    ({0, 1}, [{"seed": 2, "why": "node"}], "not evaluated"),
    ({0}, [{"seed": 1, "why": "provider"}, {"seed": 2, "why": "queue"}], "not evaluated"),
    ({0}, [{"seed": 1, "why": "budget"}, {"seed": 2, "why": "stopped"}], "fail"),
])
def test_arm_state(present, absent, want):
    assert fp.arm_state((0, 1, 2), present, absent) == want


@pytest.mark.parametrize("present, absent", [
    ({0, 1}, []),                                    # a run is missing and nothing says why
    ({0, 1, 2}, [{"seed": 2, "why": "node"}]),       # listed absent but flown
    ({0, 1}, [{"seed": 2, "why": "bored"}]),         # unknown reason
    ({0, 1}, [{"seed": 3, "why": "node"}]),          # not a seed of the arm
])
def test_arm_state_refuses_an_unexplained_set(present, absent):
    with pytest.raises(ValueError, match="absent"):
        fp.arm_state((0, 1, 2), present, absent)
```

- [ ] **Step 2:** `bash scripts/p12r/pytest.sh tests/test_sm_replication.py -q` → fails (no `G`, no `arm_state`, `verdicts` takes no arm).

- [ ] **Step 3: implement in `scripts/p12r/final_part2.py`.**

1. Constants (`REPLICATION_IDS` and its `SPANS` entry exist since Task 1): `G`, `M`, `R`, `M4_DIFF`, `PAIR_BANDS`, `PGPU_MEDIAN_090`, `WHY_FAIL`, `WHY_SKIP` with the values of `test_constants`.
2. `verdicts(rows, rule, arm="S-mlp-nosucc")`: the three literal `"S-mlp-nosucc"` in the body become `arm`; nothing else changes. Rule dicts may carry the extra key `arm`; `verdicts` does not read it.
3. `arm_state(seeds, present, absent)`: `present` = a set of seeds, `absent` = a list of `{"seed", "why"}`. `ValueError` (message contains the word `absent`) if a `why` is in neither `WHY_FAIL` nor `WHY_SKIP`, if an absent seed is in `present`, or if `set(present) | {absent seeds} != set(seeds)`. Returns `"evaluated"` when `absent` is empty; `"fail"` when any `why` is in `WHY_FAIL`; else `"not evaluated"`.
4. `m4(clu, rented)`: `diffs = [c - r ...]` (strict zip); pass = every `abs(d) <= M4_DIFF`.
5. `pair_reading(total)`: `<= 30` "collapse repeated"; `<= 150` "collapse partly repeated"; else "not interpretable".
6. `w1(hits)`: `hits` = `transitions_to` results; `ok = [h["crossed"] and h["transitions"] < PGPU_MEDIAN_090 ...]`; pass = all.

- [ ] **Step 4:** `bash scripts/p12r/pytest.sh tests/test_sm_replication.py tests/test_sm_followup.py tests/test_sm_final_part2.py tests/test_sm_final_fly.py -q` → all pass.
- [ ] **Step 5:** `git add scripts/p12r/final_part2.py tests/test_sm_replication.py && git commit -m "final_part2.py: replication span, rule constants and verdict functions"`

Note on a test above: `test_g1_needs_two_of_three_within_15` uses finals 134, 134, 142. Case 1 best 150, 150, 142 → drops 16, 16, 0 → one of three → FAIL. Case 2 best 150, 141, 142 → drops 16, 7, 0 → two of three → PASS. `test_g2…` case 4 is finals 150, 110, 100 = 360 with the lowest seed exactly 100.

---

### Task 3: `final_part2.py --span replication` (table, sentences, cost rows)

**Files:**
- Modify: `scripts/p12r/final_part2.py`
- Modify: `tests/test_sm_replication.py` (append)

**Interfaces (consumed):** everything Task 2 produced; existing `check_rows`, `tally`, `wilson`, `paired_diff`, `control_reading`, `within`, `s_curve`, `transitions_to`, `_word`.

**Interfaces (produced):**
- `cost_row(run_dir) -> dict`
- `build_replication(final_path, run_list, runs="") -> dict`
- `render_replication(result) -> list[str]`

**Result of `build_replication`** (keys, exact):

| key | value |
|---|---|
| `span` | `[1450000, 1450149]` |
| `rows` | as in `build_followup` |
| `absent` | the run list's `absent` list (`[]` if the key is missing) |
| `totals` | per arm with at least one final PyBullet row, in this order (`S-gru-nosucc`, `S-mlp-nosucc-clu`, `S-mlp-nosucc`, `S-mlp`, `S-gru`, `P-gpu`, `P-sim`): `{"seeds", "per_seed", "success", "n", "ci"}` |
| `G`, `M`, `R` | `{"state": s, "evaluated": bool, ...}`; when `s == "evaluated"` also every key of `verdicts(rows, RULE, RULE["arm"])` |
| `m4` | `{"state": M's state}` plus `m4(...)`'s keys when evaluated (cluster finals seeds 1, 2 against `S-mlp-nosucc` finals seeds 1, 2) |
| `controls` | `{"S-mlp": {"total", "reading"}, "S-gru": {"total", "reading"}}` with `control_reading` on the three finals |
| `pair` | `{"total", "reading"}`: `S-mlp` finals of seeds 1 and 2, `pair_reading` |
| `paired` | list of `{"name", "diff", "lo", "hi"}`: `"<arm> minus P-gpu"` for each of the three variant arms that has final rows, P-gpu rows restricted to that arm's present seeds; then `"S-gru-nosucc minus S-mlp-nosucc"` on the seeds both have (skipped if none) |
| `gru_sentence` | `G` evaluated and `f1` and `f2` pass and `controls["S-gru"]["reading"] == "collapse repeated"` |
| `cluster_sentence` | `M` evaluated and `f1` and `f2` pass and `pair["reading"] == "collapse repeated"` |
| `gap` | as in `build_followup` |
| `cost` | `[]` without `runs`; else one `cost_row` per run-list entry of the arms `S-gru-nosucc` and `S-mlp-nosucc-clu`, in list order |
| `w1` | `{"state": s}` plus `w1(...)`'s keys when `s == "evaluated"`. `s` = M's state if that is not "evaluated"; else `"not read"` without `runs`; else `"not evaluated (budget)"` if a cluster cost row has `"0.9" == "not scored"`; else `"evaluated"` on the cluster rows' 0.90 hits |

Rules:
- The file must be `{"meta": {"span": "replication", ...}, "rows": [...]}`; another or missing `meta.span` → `ValueError(f"the file is of span {span}")` (`None` when there is no meta). Rows pass `check_rows(rows, SPANS["replication"])`.
- State of `G` = `arm_state(G["seeds"], seeds with a final PyBullet row of the arm, absent entries of the arm)`; `M` alike. `R` is always evaluated (`verdicts` raises if a row is missing). An `absent` entry of an arm other than the two new arms → `ValueError` containing `absent`; so does an entry with `why == "budget"` on an arm other than `S-mlp-nosucc-clu` (spec 15.16 item 1: only a cluster run can be left out by the budget rule), as part of the same absent-arm check. The meta check, `check_rows`, the absent-arm check and the two `arm_state` calls run in this order, before any verdict is computed. Then, still before any verdict: every run-list entry `(arm, seed)` must have a final PyBullet row, else `ValueError(f"no final PyBullet row of {arm} seed {seed}")` for the first such entry in list order.
- `cost_row(run_dir)`: `meta = ckpt-074999/meta.json`; returns `{"run": <dir name>, "transitions", "wall_s", "imagined", "rms_step7": {group: value}, "0.9": hit, "0.95": hit}`; `rms_step7` from `ckpt-074999/wm_heldout.json` (each group's `rms_step7`); `hit` = `transitions_to(s_curve(run_dir), thr)`, or the string `"not scored"` for both thresholds if any `snap-NNNNNN` directory of the run lacks `score.json` or the run has no `snap-` directory.

Printed lines of `render_replication` (exact formats; `{W}` = `_word(pass)`):

```
REPLICATION span 1450000-1450149 (PyBullet unless marked)
ROW ...                                   (the ROW format of render_followup)
TOTAL {arm} final: {k}/{n} (95% {lo:.3f}-{hi:.3f}) seeds {seeds} per seed {a b c}
G1 no collapse (final >= best_on_c - 15, 2 of 3 runs): {W} final {list} best_on_c {list}
G2 final policy works (>= 360 of 450, each seed >= 100): {W} total {t}
G3 within 45 of P-gpu (read with G2): {W} diff {d:+d}
M1 no collapse (final >= best_on_c - 15, both runs): {W} final {list} best_on_c {list}
M2 final policy works (>= 240 of 300, each seed >= 100): {W} total {t}
M3 within 30 of P-gpu seeds 1 and 2 (read with M2): {W} diff {d:+d}
M4 no gross machine effect (cluster minus rented, at most 15 per seed): {W} diffs {list}
R1 final policy works (>= 360 of 450, each seed >= 100): {W} total {t}
R2 within 45 of P-gpu (read with R1): {W} diff {d:+d}
CONTROL S-mlp final: {t} -> {reading}
CONTROL S-gru final: {t} -> {reading}
CONTROL cluster pair mlp-s1 + mlp-s2 final: {t} of 300 -> {reading}
PAIRED {name}: {diff:+d} (95% {lo:+.1f} to {hi:+.1f})
SENTENCE GRU no-late-collapse allowed: {bool}
SENTENCE cluster causal wording allowed: {bool}; also needs the hardware/pool/image check of 15.16 item 5 (run sheet)
GAP ...                                   (the GAP format of render_followup)
W1 cluster runs cross 0.90 below 2461696 transitions: {W} {ok list}
COST {run}: transitions {t} wall_s {w:.0f} imagined {i} rms_step7 {group=value:.4f ...} 0.9 {x} 0.95 {x}
ABSENT {arm} s{seed}: {why}
```

- For a block whose state is `"fail"`, each of its criterion lines (G1–G3; M1–M4 and W1) reads `{name}: FAIL (a run was stopped or late, spec 15.16 item 1)`. For `"not evaluated"`: one line `G1-G3: not evaluated (n < 3)` / `M1-M4, W1: not evaluated (n < 2)`. W1 with state `"not read"` prints `W1: not read (no --runs)`; with `"not evaluated (budget)"` prints `W1: not evaluated (budget)`.
- In a COST line `{x}` is `not scored`, or `crossed at {transitions} ({wall_s} s)`, or `never`.
- In a TOTAL line `{seeds}` is the Python list of the arm's seeds (`[0, 1, 2]`) and `{a b c}` is the per-seed successes joined by single spaces (`140 141 142`). Every `{list}` prints as a Python list. `render_replication` returns a list of lines.
- A block whose state is `"not evaluated"` prints its one combined line and no other line of the block: for M that means no `M1`–`M4` line and no separate `W1` line.

- [ ] **Step 1: append the tests.**

```python
def _e(arm, seed, run, labels="select", kind="s", root="runs"):
    return {"arm": arm, "seed": seed, "kind": kind, "root": root, "run": run, "labels": labels}


def full():
    """The 20 runs of spec 15.7 as a literal, so that an `absent` commit to the file changes one test only."""
    best = {0: "ckpt-008000", 1: "ckpt-012000", 2: "ckpt-004000"}
    return {"rows": (
        [_e("S-gru-nosucc", s, f"rent-gru-s{s}-nosucc") for s in (0, 1, 2)]
        + [_e("S-mlp-nosucc-clu", s, f"clu-mlp-s{s}-nosucc") for s in (1, 2)]
        + [_e("S-mlp-nosucc", s, f"rent-mlp-s{s}-nosucc",
              {"final": "ckpt-074999", "best_on_c": best[s], "median_of_last3": "ckpt-068000"}) for s in (0, 1, 2)]
        + [_e("S-mlp", s, f"mlp-s{s}", {"final": "ckpt-074999"}) for s in (0, 1, 2)]
        + [_e("S-gru", s, f"gru-s{s}", {"final": "ckpt-074999"}) for s in (0, 1, 2)]
        + [_e("P-gpu", s, f"ppo-s{s}", {"final": "ckpt-000307200000"}, kind="ppo") for s in (0, 1, 2)]
        + [_e("P-sim", s, f"psim-s{s}", {"final": "ckpt-final"}, kind="ppo", root="psim") for s in (0, 1, 2)])}


def files(tmp_path, rows, absent=(), span="replication"):
    final = tmp_path / "FINAL-replication.json"
    final.write_text(json.dumps({"meta": {"span": span}, "rows": rows}), encoding="utf-8")
    gone = {(a["arm"], a["seed"]) for a in absent}
    runs = [e for e in full()["rows"] if (e["arm"], e["seed"]) not in gone]
    (tmp_path / "list.json").write_text(json.dumps({"rows": runs, "absent": list(absent)}), encoding="utf-8")
    return final, tmp_path / "list.json"


def without(rows, arm, seed):
    return [r for r in rows if (r["arm"], r["seed"]) != (arm, seed)]


def test_the_whole_table_when_everything_passes(tmp_path):
    res = fp.build_replication(*files(tmp_path, table()))
    assert res["span"] == [1450000, 1450149] and len(res["rows"]) == 56 and res["absent"] == []
    assert list(res["totals"]) == ["S-gru-nosucc", "S-mlp-nosucc-clu", "S-mlp-nosucc", "S-mlp", "S-gru",
                                   "P-gpu", "P-sim"]
    assert res["totals"]["S-mlp-nosucc-clu"]["seeds"] == [1, 2] and res["totals"]["S-mlp-nosucc-clu"]["n"] == 300
    assert res["totals"]["S-gru-nosucc"]["success"] == 423
    assert [res[k]["state"] for k in ("G", "M", "R", "m4")] == ["evaluated"] * 4
    assert all(res[k][f]["pass"] for k in ("G", "M", "R") for f in ("f1", "f2", "f3"))
    assert res["m4"]["diffs"] == [-1, -1] and res["m4"]["pass"] is True
    assert res["controls"] == {"S-mlp": {"total": 9, "reading": "collapse repeated"},
                               "S-gru": {"total": 15, "reading": "collapse repeated"}}
    assert res["pair"] == {"total": 6, "reading": "collapse repeated"}
    assert [p["name"] for p in res["paired"]] == ["S-gru-nosucc minus P-gpu", "S-mlp-nosucc-clu minus P-gpu",
                                                  "S-mlp-nosucc minus P-gpu", "S-gru-nosucc minus S-mlp-nosucc"]
    assert [p["diff"] for p in res["paired"]] == [423 - 416, 291 - 278, 440 - 416, 423 - 440]
    assert res["gru_sentence"] is True and res["cluster_sentence"] is True
    assert len(res["gap"]) == 20 and res["cost"] == [] and res["w1"] == {"state": "not read"}
    lines = fp.render_replication(res)
    assert lines[0] == "REPLICATION span 1450000-1450149 (PyBullet unless marked)"
    for want in ("G1 no collapse (final >= best_on_c - 15, 2 of 3 runs): PASS final [140, 141, 142] "
                 "best_on_c [140, 141, 142]",
                 "M1 no collapse (final >= best_on_c - 15, both runs): PASS final [145, 146] best_on_c [145, 146]",
                 "G2 final policy works (>= 360 of 450, each seed >= 100): PASS total 423",
                 "G3 within 45 of P-gpu (read with G2): PASS diff +7",
                 "M2 final policy works (>= 240 of 300, each seed >= 100): PASS total 291",
                 "M3 within 30 of P-gpu seeds 1 and 2 (read with M2): PASS diff +13",
                 "M4 no gross machine effect (cluster minus rented, at most 15 per seed): PASS diffs [-1, -1]",
                 "R1 final policy works (>= 360 of 450, each seed >= 100): PASS total 440",
                 "R2 within 45 of P-gpu (read with R1): PASS diff +24",
                 "CONTROL S-mlp final: 9 -> collapse repeated",
                 "CONTROL S-gru final: 15 -> collapse repeated",
                 "CONTROL cluster pair mlp-s1 + mlp-s2 final: 6 of 300 -> collapse repeated",
                 "SENTENCE GRU no-late-collapse allowed: True",
                 "SENTENCE cluster causal wording allowed: True; also needs the hardware/pool/image check of "
                 "15.16 item 5 (run sheet)",
                 "W1: not read (no --runs)"):
        assert want in lines, want
    total = next(line for line in lines if line.startswith("TOTAL S-gru-nosucc final: "))
    assert total.startswith("TOTAL S-gru-nosucc final: 423/450 (95% 0.")
    assert total.endswith(") seeds [0, 1, 2] per seed 140 141 142")
    assert sum(line.startswith("PAIRED S-gru-nosucc minus P-gpu: +7 (95% ") for line in lines) == 1
    assert sum(line.startswith("TOTAL ") for line in lines) == 7
    assert sum(line.startswith("PAIRED ") for line in lines) == 4
    assert sum(line.startswith("ROW ") for line in lines) == 56
    assert sum(line.startswith("GAP ") for line in lines) == 20


def test_the_sentences_need_their_control(tmp_path):
    res = fp.build_replication(*files(tmp_path, table({"S-gru": {0: 20, 1: 20, 2: 6}})))
    assert res["controls"]["S-gru"]["reading"] == "collapse partly repeated" and res["gru_sentence"] is False
    assert res["cluster_sentence"] is True
    res = fp.build_replication(*files(tmp_path, table({"S-mlp": {0: 0, 1: 16, 2: 15}})))
    assert res["pair"] == {"total": 31, "reading": "collapse partly repeated"}
    assert res["cluster_sentence"] is False and res["controls"]["S-mlp"]["reading"] == "collapse repeated"
    res = fp.build_replication(*files(tmp_path, table({"S-gru-nosucc": {0: 120, 1: 120, 2: 119}})))
    assert res["G"]["f2"]["pass"] is False and res["gru_sentence"] is False


def test_each_sentence_needs_both_of_its_criteria(tmp_path):
    # G1 fails alone: drops of 20, 20, 0 (one of three within 15); total 402 keeps G2
    res = fp.build_replication(*files(tmp_path, table({"S-gru-nosucc": {0: 130, 1: 130, 2: 142}},
                                                      best={"S-gru-nosucc": {0: 150, 1: 150, 2: 142}})))
    assert (res["G"]["f1"]["pass"], res["G"]["f2"]["pass"]) == (False, True)
    assert res["gru_sentence"] is False and res["cluster_sentence"] is True
    # M1 fails alone: seed 1 drops 16; total 277 keeps M2; cluster minus rented is -15, -1 (M4 passes)
    res = fp.build_replication(*files(tmp_path, table({"S-mlp-nosucc-clu": {1: 131, 2: 146}},
                                                      best={"S-mlp-nosucc-clu": {1: 147, 2: 146}})))
    assert (res["M"]["f1"]["pass"], res["M"]["f2"]["pass"]) == (False, True) and res["m4"]["pass"] is True
    assert res["cluster_sentence"] is False and res["gru_sentence"] is True
    # M2 fails alone: total 239 and seed 2 under 100; best defaults to final, so M1 passes
    res = fp.build_replication(*files(tmp_path, table({"S-mlp-nosucc-clu": {1: 141, 2: 98}})))
    assert (res["M"]["f1"]["pass"], res["M"]["f2"]["pass"]) == (True, False)
    assert res["cluster_sentence"] is False and res["gru_sentence"] is True


def test_budget_is_a_reason_for_the_cluster_arm_only(tmp_path):
    with pytest.raises(ValueError, match="absent"):
        fp.build_replication(*files(tmp_path, without(table(), "S-gru-nosucc", 2),
                                    [{"arm": "S-gru-nosucc", "seed": 2, "why": "budget"}]))


@pytest.mark.parametrize("arm", ["S-mlp-nosucc", "S-mlp", "S-gru", "P-gpu", "P-sim"])
def test_a_listed_run_without_a_final_row_stops_the_tool(tmp_path, arm):
    with pytest.raises(ValueError, match=f"no final PyBullet row of {arm} seed 2"):
        fp.build_replication(*files(tmp_path, without(table(), arm, 2)))


def test_both_cluster_runs_absent_for_budget(tmp_path):
    absent = [{"arm": "S-mlp-nosucc-clu", "seed": s, "why": "budget"} for s in (1, 2)]
    rows = without(without(table(), "S-mlp-nosucc-clu", 1), "S-mlp-nosucc-clu", 2)
    final, run_list = files(tmp_path, rows, absent)
    res = fp.build_replication(final, run_list, runs_dir(tmp_path))
    assert res["M"] == {"state": "not evaluated", "evaluated": False}
    assert res["m4"] == {"state": "not evaluated"} and res["w1"] == {"state": "not evaluated"}
    assert "S-mlp-nosucc-clu" not in res["totals"] and res["cluster_sentence"] is False
    assert [p["name"] for p in res["paired"]] == ["S-gru-nosucc minus P-gpu", "S-mlp-nosucc minus P-gpu",
                                                  "S-gru-nosucc minus S-mlp-nosucc"]
    assert [c["run"] for c in res["cost"]] == ["rent-gru-s0-nosucc", "rent-gru-s1-nosucc", "rent-gru-s2-nosucc"]
    assert res["G"]["state"] == "evaluated" and res["gru_sentence"] is True
    lines = fp.render_replication(res)
    assert "M1-M4, W1: not evaluated (n < 2)" in lines
    assert "ABSENT S-mlp-nosucc-clu s1: budget" in lines and "ABSENT S-mlp-nosucc-clu s2: budget" in lines
    assert not any(line.startswith(("M1 ", "M2 ", "M3 ", "M4 ", "W1")) for line in lines)


def test_m4_fails_alone(tmp_path):
    res = fp.build_replication(*files(tmp_path, table({"S-mlp-nosucc-clu": {1: 130, 2: 146}})))
    assert res["m4"]["diffs"] == [-16, -1] and res["m4"]["pass"] is False and res["M"]["f2"]["pass"] is True
    assert ("M4 no gross machine effect (cluster minus rented, at most 15 per seed): FAIL diffs [-16, -1]"
            in fp.render_replication(res))


@pytest.mark.parametrize("why, state, line", [
    ("stopped", "fail", "G2: FAIL (a run was stopped or late, spec 15.16 item 1)"),
    ("late", "fail", "G1: FAIL (a run was stopped or late, spec 15.16 item 1)"),
    ("node", "not evaluated", "G1-G3: not evaluated (n < 3)"),
    ("provider", "not evaluated", "G1-G3: not evaluated (n < 3)"),
])
def test_an_absent_gru_run(tmp_path, why, state, line):
    absent = [{"arm": "S-gru-nosucc", "seed": 2, "why": why}]
    res = fp.build_replication(*files(tmp_path, without(table(), "S-gru-nosucc", 2), absent))
    assert res["G"] == {"state": state, "evaluated": False} and res["gru_sentence"] is False
    assert res["totals"]["S-gru-nosucc"]["seeds"] == [0, 1] and res["M"]["state"] == "evaluated"
    assert [p["diff"] for p in res["paired"]][0] == (140 + 141) - (138 + 139)
    lines = fp.render_replication(res)
    assert line in lines and f"ABSENT S-gru-nosucc s2: {why}" in lines


@pytest.mark.parametrize("why, state, lines_want", [
    ("budget", "not evaluated", ["M1-M4, W1: not evaluated (n < 2)"]),
    ("stopped", "fail", ["M4: FAIL (a run was stopped or late, spec 15.16 item 1)",
                         "W1: FAIL (a run was stopped or late, spec 15.16 item 1)"]),
])
def test_an_absent_cluster_run(tmp_path, why, state, lines_want):
    absent = [{"arm": "S-mlp-nosucc-clu", "seed": 2, "why": why}]
    res = fp.build_replication(*files(tmp_path, without(table(), "S-mlp-nosucc-clu", 2), absent))
    assert res["M"]["state"] == state and res["m4"] == {"state": state} and res["w1"] == {"state": state}
    assert res["cluster_sentence"] is False and res["G"]["state"] == "evaluated"
    lines = fp.render_replication(res)
    assert all(want in lines for want in lines_want)


def test_an_unexplained_or_wrong_absence_stops_the_tool(tmp_path):
    with pytest.raises(ValueError, match="absent"):
        fp.build_replication(*files(tmp_path, without(table(), "S-gru-nosucc", 2)))
    with pytest.raises(ValueError, match="absent"):
        fp.build_replication(*files(tmp_path, table(), [{"arm": "S-gru-nosucc", "seed": 2, "why": "node"}]))
    with pytest.raises(ValueError, match="absent"):
        fp.build_replication(*files(tmp_path, without(table(), "P-gpu", 2),
                                    [{"arm": "P-gpu", "seed": 2, "why": "node"}]))


def test_rows_of_another_span_or_file_stop_the_tool(tmp_path):
    rows = table()
    rows[0] = row("S-gru-nosucc", 0, "final", 140, lids=range(1440000, 1440150))
    with pytest.raises(ValueError, match="is not on 1450000-1450149"):
        fp.build_replication(*files(tmp_path, rows))
    with pytest.raises(ValueError, match="the file is of span followup"):
        fp.build_replication(*files(tmp_path, table(), span="followup"))
    final, run_list = files(tmp_path, table())
    final.write_text(json.dumps({"rows": table()}), encoding="utf-8")
    with pytest.raises(ValueError, match="the file is of span None"):
        fp.build_replication(final, run_list)


def test_before_the_gpusim_rows_the_gap_list_is_empty(tmp_path):
    res = fp.build_replication(*files(tmp_path, table(gpusim=False)))
    assert res["gap"] == [] and len(res["rows"]) == 36 and res["G"]["state"] == "evaluated"


def make_run(root, name, snaps=((99, 0.91), (199, 0.92)), scored=True):
    run = root / name
    for label, it, gp in (("ckpt-000999", 999, 0.50), ("ckpt-074999", 74999, 0.96)):
        d = run / label
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"iteration": it, "transitions": (it + 1) * 4096,
                                                 "wall_s": float(it), "imagined": (it + 1) * 10,
                                                 "cfg": {"n_envs": 4096}}), encoding="utf-8")
        (d / "score.json").write_text(json.dumps({"gp_mean": gp}), encoding="utf-8")
    (run / "ckpt-074999" / "wm_heldout.json").write_text(json.dumps(
        {"root_pos": {"rms_step7": 0.0026, "rms_mean": 0.0012}, "drpy": {"rms_step7": 0.0023, "rms_mean": 0.002}}),
        encoding="utf-8")
    log = []
    for it, gp in snaps:
        d = run / f"snap-{it:06d}"
        d.mkdir()
        if scored:
            (d / "score.json").write_text(json.dumps({"gp_mean": gp}), encoding="utf-8")
        log.append(json.dumps({"iteration": it, "wall_s": it / 2}))
    (run / "log.jsonl").write_text("\n".join(log), encoding="utf-8")
    return run


def test_cost_row(tmp_path):
    got = fp.cost_row(make_run(tmp_path, "clu-mlp-s1-nosucc"))
    assert got["run"] == "clu-mlp-s1-nosucc" and got["transitions"] == 307_200_000
    assert got["wall_s"] == 74999.0 and got["imagined"] == 750_000
    assert got["rms_step7"] == {"root_pos": 0.0026, "drpy": 0.0023}
    assert got["0.9"] == {"crossed": True, "index": 0, "transitions": 409_600, "wall_s": 49.5}
    assert got["0.95"] == {"crossed": False, "index": None, "transitions": 307_200_000 + 4_096_000, "wall_s": None}


@pytest.mark.parametrize("kw", [{"scored": False}, {"snaps": ()}])
def test_cost_row_of_an_unscored_run(tmp_path, kw):
    got = fp.cost_row(make_run(tmp_path, "rent-gru-s0-nosucc", **kw))
    assert got["0.9"] == "not scored" and got["0.95"] == "not scored" and got["transitions"] == 307_200_000


def runs_dir(tmp_path, slow=None, unscored=None):
    for e in full()["rows"]:
        if e["arm"] in NEW:
            snaps = ((699, 0.91), (799, 0.92)) if e["run"] == slow else ((99, 0.91), (199, 0.92))
            make_run(tmp_path / "runs", e["run"], snaps=snaps, scored=e["run"] != unscored)
    return tmp_path / "runs"


def test_w1_and_the_cost_rows_with_runs(tmp_path):
    final, run_list = files(tmp_path, table())
    res = fp.build_replication(final, run_list, runs_dir(tmp_path))
    assert [c["run"] for c in res["cost"]] == ["rent-gru-s0-nosucc", "rent-gru-s1-nosucc", "rent-gru-s2-nosucc",
                                               "clu-mlp-s1-nosucc", "clu-mlp-s2-nosucc"]
    assert res["w1"] == {"state": "evaluated", "ok": [True, True], "pass": True}
    lines = fp.render_replication(res)
    assert "W1 cluster runs cross 0.90 below 2461696 transitions: PASS [True, True]" in lines
    assert sum(line.startswith("COST ") for line in lines) == 5


def test_w1_fails_for_a_slow_cluster_run_and_ignores_rented_runs(tmp_path):
    final, run_list = files(tmp_path, table())
    # 700 * 4096 = 2 867 200 transitions, above the P-gpu median
    res = fp.build_replication(final, run_list, runs_dir(tmp_path / "a", slow="clu-mlp-s2-nosucc"))
    assert res["w1"] == {"state": "evaluated", "ok": [True, False], "pass": False}
    res = fp.build_replication(final, run_list, runs_dir(tmp_path / "b", slow="rent-gru-s0-nosucc"))
    assert res["w1"]["pass"] is True


def test_w1_is_not_evaluated_when_a_cluster_run_is_unscored(tmp_path):
    final, run_list = files(tmp_path, table())
    res = fp.build_replication(final, run_list, runs_dir(tmp_path / "a", unscored="clu-mlp-s1-nosucc"))
    assert res["w1"] == {"state": "not evaluated (budget)"}
    assert "W1: not evaluated (budget)" in fp.render_replication(res)
    res = fp.build_replication(final, run_list, runs_dir(tmp_path / "b", unscored="rent-gru-s1-nosucc"))
    assert res["w1"]["state"] == "evaluated"
    assert any(line.startswith("COST rent-gru-s1-nosucc:") and line.endswith("0.9 not scored 0.95 not scored")
               for line in fp.render_replication(res))


def test_main_replication(tmp_path, capsys):
    final, run_list = files(tmp_path, table())
    out = tmp_path / "o" / "replication.json"
    assert fp.main(["--span", "replication", "--final", str(final), "--run-list", str(run_list),
                    "--out", str(out)]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "REPLICATION span 1450000-1450149 (PyBullet unless marked)"
    assert json.loads(out.read_text(encoding="utf-8"))["gru_sentence"] is True
    with pytest.raises(ValueError, match="--span replication needs --run-list"):
        fp.main(["--span", "replication", "--final", str(final)])
```

- [ ] **Step 2:** `bash scripts/p12r/pytest.sh tests/test_sm_replication.py -q` → the appended tests fail (`build_replication` missing), Task 2's pass.
- [ ] **Step 3:** implement `cost_row`, `build_replication`, `render_replication` after `render_followup`, by the table, rules and line formats above; in `main`, `--span replication` requires `--run-list` (`ValueError("--span replication needs --run-list")`), calls `build_replication(a.final, a.run_list, a.runs)` and prints `render_replication`; `--out` works as for the other spans. Module docstring: one paragraph for `--span replication`. In `main`, delete the Task 1 guard line `if a.span == "replication": raise ValueError("--span replication: not built yet")`.
- [ ] **Step 4:** `bash scripts/p12r/pytest.sh tests/test_sm_replication.py tests/test_sm_followup.py tests/test_sm_final_part2.py -q` → all pass.
- [ ] **Step 5:** `git add scripts/p12r/final_part2.py tests/test_sm_replication.py && git commit -m "final_part2.py: --span replication table, verdicts and cost rows"`

Arithmetic used by the tests (defaults of `FIN`): S-gru-nosucc 423, cluster 291, rented 440, P-gpu 416 (seeds 1 + 2 = 278), controls 9 and 15, cluster pair 6.

---

### Task 4: the launcher command for arm `gru` equals `train.sbatch`'s

**Files:**
- Modify: `tests/test_p12r_cloud_sh.py` lines 24–42 only

- [ ] **Step 1:** `_sbatch_tokens(variant)` becomes `_sbatch_tokens(variant, arm)` with `"ARM": arm` in `env`; the test becomes

```python
@pytest.mark.parametrize("arm", ["mlp", "gru"])
@pytest.mark.parametrize("variant", ["", "nosucc"])
def test_command_equals_train_sbatch(variant, arm):
    r = subprocess.run(["bash", SH, "--print-command", arm, "0", "75000", "/x/out", variant],
                       capture_output=True, text=True, check=False, env={**os.environ, "P12R_PY": "python3"})
    assert r.returncode == 0, r.stdout + r.stderr
    mine = shlex.split(r.stdout.strip())
    assert mine[0] == "python"
    assert _mask(mine[1:]) == _mask(_sbatch_tokens(variant, arm))
    assert mine[mine.index("--arm") + 1] == arm
    assert ("--no-success-term" in mine) == (variant == "nosucc") and "--compile" in mine
```

- [ ] **Step 2:** `bash scripts/p12r/pytest.sh tests/test_p12r_cloud_sh.py -q` → all pass (4 command cases). No launcher code changes: if a `gru` case fails, stop and report; the fix is Claude's decision.
- [ ] **Step 3:** `git add tests/test_p12r_cloud_sh.py && git commit -m "cloud launcher: command-equality test covers arm gru"`

---

### Task 5 (Claude): mutants, real-file check, gates, run sheets, freeze

- [ ] `scripts/p12r/p15_mutants.sh`, each mutant killed by the new tests (and a known-good run of the script first): `REPLICATION_IDS` moved to 1440000 and to 1450001 (each script); `LIST_SPANS` without `"replication"`; each `REPLICATION_RULES` field of each arm changed (run pattern, kind, root, select, cfg); the run/kind/root rule removed; `check_cfg` returning without comparing, ignoring the seed, ignoring `no_success_term`; `merge_refs` keeping the last label silently; the stamped-file refusal removed; `G`/`M`/`R` thresholds ±1 each; `M4_DIFF` 14 and 16; `PAIR_BANDS` 29/31 and 149/151; `PGPU_MEDIAN_090` ±1 and `<` → `<=`; `arm_state` treating `stopped` as skip and `node` as fail; M3 using all three P-gpu seeds; `gru_sentence` without the control condition, without `f1`, without `f2`; `cluster_sentence` without `f1`, without `f2`; `budget` accepted for the GRU arm; the missing-final-row check removed; `cluster_sentence` using `controls["S-mlp"]` instead of the pair; `cost_row` scoring a run with an unscored snapshot; the cloud launcher with `--arm mlp` hard-coded (Task 4).
- [ ] Flight functions unchanged: `git diff f1bcf80 -- scripts/p12r/final_fly.py` shows no line inside the functions named in Global Constraints.
- [ ] Real-file check, no flight: `merge_refs` + `list_targets(..., rules=REPLICATION_RULES)` label rules run locally against `runs/phase12r/part2-small/final/FINAL.json` for the S-mlp, S-gru, P-gpu and P-sim entries (the rented labels are rechecked by the tool on the cluster against `FINAL-followup.json`, which exists only there); `check_cfg` run against the local `mlp-s*`/`gru-s*` `ckpt-074999/meta.json`. The local run directories hold only `meta.json`, `score.json` and `wm_heldout.json` (no `actor.pt`), so the check uses a 12-entry subset list (S-mlp, S-gru, P-gpu, P-sim) and passes when the label rules pass and the only error is the `check_files` one ("no actor.pt"); `check_cfg` is called directly on the six S `meta.json` files.
- [ ] Gates: full suite in WSL in the background (`bash scripts/p12r/pytest.sh`), ruff ≤ 322, port-guard not applicable (no port is touched; `tools/port-guard.py` is not in this repo), the gpusim fp64 and fp32 gates (owed on this branch).
- [ ] Run sheets (content below) into `cloud-runsheet.md` ("Replication: three GRU runs") and `cluster-runsheet.md` ("Replication final test (spec 15)").
- [ ] Live smoke: none with real flights is possible before the test itself (the span may be flown once). In its place, recorded as such in part2-results.md: unchanged flight functions; every refusal before any flight (tests); the real-file label check; `final_part2.py --span followup` re-run on the local `final14` rows gives the committed section-14 table byte for byte (no regression of the shared functions).
- [ ] Freeze commit (spec 15.11): plan status, run sheets, mutant script. Pushed to the fork `yikai` only on the user's yes, before any launch; hash and push time into part2-results.md.

---

## Run-sheet content (the lines the user types)

**Order (spec 15.14):** freeze pushed → `sshare` reading → launches → runs end and are copied → C flights → one PyBullet job → snapshot scoring → GPU-simulator job → table.

**Cluster, before launch** (Jupyter-app terminal; `R=/scratch/$USER/p12r/runs`, `W=/scratch/$USER/p12r`):

```bash
sshare -U -u $USER -o Account,GrpTRESMins,GrpTRESRaw%80        # A100-minutes used and CPU-minutes used
sacct -X -j 72160,72300,72301,72302,72152 --format=JobID,JobName,State,Elapsed
```

Rule on the reading alone (15.16 item 4): at least 64 GPU-hours left → both runs; 32 to 63 → seed 1 only (seed 2 gets an `absent` entry `budget`); under 32 → none (both `budget`). Each 32-hour job also reserves 23 040 CPU-minutes; the flights need the CPU-minutes left after that (job 72152's elapsed × 24 workers × 1.5 for 36 rows, plus five C-flight jobs).

```bash
sbatch --time=32:00:00 scripts/p12r/hpc/train.sbatch mlp 1 75000 $R/clu-mlp-s1-nosucc nosucc
sbatch --time=32:00:00 scripts/p12r/hpc/train.sbatch mlp 2 75000 $R/clu-mlp-s2-nosucc nosucc
```

A node failure: resubmit by hand with the largest `--time` the allocation holds (15.16 item 2); marked in part2-results.md.

**Rented, on each of the three instances** (setup, check 0 and check 1 as in cloud-runsheet.md; then check 2 for `gru`, then the run; SEED = 0, 1, 2 on instances 1, 2, 3):

```bash
P12R_NO_POWEROFF=1 bash $L/train_cloud.sh gru 0 300 $RUNS/chk2-gru nosucc      # limits: 1.7 s/it, 36864 MiB
bash $L/train_cloud.sh gru SEED 75000 $RUNS/rent-gru-sSEED-nosucc nosucc
```

**After the runs are copied to `$R`** (cluster, repo at the freeze commit):

```bash
for r in rent-gru-s0-nosucc rent-gru-s1-nosucc rent-gru-s2-nosucc clu-mlp-s1-nosucc clu-mlp-s2-nosucc; do sbatch --time=02:00:00 scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/select_part2.py --run $R/$r --out $W/select/$r.json; done

# must print "No such file or directory"
ls $W/final15

# the 36 PyBullet rows, one job
sbatch scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/final_fly.py --span replication --run-list scripts/p12r/replication-runs.json --reference $W/final/FINAL.json --reference $W/final14/FINAL-followup.json --commit $(git rev-parse HEAD) --runs $R --select $W/select --final $W/final15/FINAL-replication.json --sim pybullet --psim-train $W/psim/train --workers 24

# snapshot scores, one job per new run (cluster runs first; rented runs dropped if under 4.25 GPU-hours are left)
for r in clu-mlp-s1-nosucc clu-mlp-s2-nosucc rent-gru-s0-nosucc rent-gru-s1-nosucc rent-gru-s2-nosucc; do sbatch --time=00:45:00 scripts/p12r/hpc/gpu.sbatch scripts/p12r/score_snaps.py --run $R/$r --score-pool /scratch/$USER/p12r-pools/score.pt; done

# the 20 GPU-simulator rows, after "FINAL pybullet rows 36/36"
sbatch scripts/p12r/hpc/gpu.sbatch scripts/p12r/final_fly.py --span replication --run-list scripts/p12r/replication-runs.json --reference $W/final/FINAL.json --reference $W/final14/FINAL-followup.json --commit $(git rev-parse HEAD) --runs $R --select $W/select --final $W/final15/FINAL-replication.json --sim gpusim --psim-train $W/psim/train

# table, verdicts, cost rows
sbatch --time=00:10:00 scripts/p12r/hpc/fly_cpu.sbatch scripts/p12r/final_part2.py --span replication --final $W/final15/FINAL-replication.json --runs $R --run-list scripts/p12r/replication-runs.json --out $W/final15/replication.json
```

(The `score_snaps.py` arguments are those of cluster-runsheet.md line 90: the same saved score pool as the main runs.)

**Notes written into the run-sheet sections:**
- Cut-off (spec 15.10): a run that has not reached `ckpt-074999` by 2026-12-16 00:00 EST is recorded as not finished (`late`, unless a node, provider or queue failure is recorded) and is not flown.
- PC fallback (spec 15.14): the PC is used only if the queue would pass 2026-12-18, and then all 36 rows are flown on the PC, with `FINAL-followup.json` copied from the cluster first.
- Check 2 for `gru` writes to `$RUNS/chk2-gru`; the speed line of cloud-runsheet.md line 120 is typed with `$RUNS/chk2-gru/log.jsonl`.
- `W1: not evaluated (budget)` is printed for any cluster run with an unscored snapshot. If a scoring job failed or has not run, it is rerun before the table is read; the report says "budget" only when scoring was dropped under the 4.25 GPU-hour rule.

**A run that does not count** (15.10, 15.16 item 1): before the PyBullet job, one commit removes its entry from `rows` of `replication-runs.json` and adds `{"arm", "seed", "why"}` to `absent`; Claude changes `test_the_committed_run_list_is_the_20_runs_of_spec_15_7` in the same commit (the only test that reads the committed file; every other test builds on the literal `full()`). That commit is the flight commit. No other change to the list after the freeze.

**Causal sentence, manual check (15.16 item 5):** for each cluster run against main run mlp-s1 / mlp-s2: `diff $R/clu-mlp-sS-nosucc/hardware.txt $R/mlp-sS/hardware.txt` empty; `sha256sum /scratch/$USER/p12r-pools/*.pt` recorded at launch and compared with a value recorded for the main runs if one exists (if none was recorded, the sentence is reported with "pool files at the same path; their hash at the time of the main runs was not recorded"); `image.txt` and the overlay unchanged where recorded (`train.sbatch` records only `hardware.txt`). The result is written beside the `SENTENCE cluster` line in part2-results.md; the tool prints only "allowed" subject to this check.

## Choices made here that the spec leaves open (for the user)

1. **`followup` is not added to `SPENT`.** The follow-up span stays protected by its stamp (commit, workers, host), as now; only `final` is refused in code. Adding it would break the follow-up tests' use of the path. Minimal change; say if you want it refused too.
2. **The `absent` key of the run list** records each run that does not count with one of six reasons. `stopped`/`late` make every criterion of that arm FAIL; `node`/`provider`/`queue`/`budget` make the arm "not evaluated". The table tool stops if a run is missing without a reason. (Spec 15.16 item 1 fixes the rule, not where it is written down.)
3. **Check 2 limits for `gru` on rented instances:** 1.7 s per iteration (cluster GRU 1.26–1.37 s; the same 25 % headroom as the MLP limit of 1.5 over 1.2) and 36 864 MiB (cluster GRU peak 26.6 GB).
4. **Two `--reference` files**, merged; a label on which they disagree stops the tool. Needed because the rented labels are only in `FINAL-followup.json` and the S-gru labels only in job 63732's `FINAL.json`.
5. **The rented S-mlp-nosucc labels in the committed list** (`ckpt-008000`, `ckpt-012000`, `ckpt-004000` best-on-C; `ckpt-068000` median-of-last-3) are transcribed from the local copy `runs/phase12r/part2-small/final14/followup-rows.json`. The tool rechecks them on the cluster against `FINAL-followup.json` before any flight and stops on a mismatch.
6. **Each S save's own `meta.json` is checked** against its arm (`cfg.arm`, `cfg.seed`, `cfg.no_success_term`). This is the "wrong arm for a label" test of 15.7. PPO saves have no such record and are checked by run name, root and reference label only.
7. **W1 and the cost rows need `--runs`**; without it the table prints `W1: not read (no --runs)`. A cluster run with an unscored snapshot gives `W1: not evaluated (budget)` (15.16 item 4). P-gpu's wall-clock beside the cluster rows is taken from the existing section of part2-results.md, not recomputed.
8. **Paired differences** use, for each variant arm, the P-gpu rows of that arm's own seeds (cluster arm: seeds 1 and 2).
9. **The cluster-pair control** in the tool is the total of the `S-mlp` finals of seeds 1 and 2 with the bands 30/150 of 15.16 item 5 (the older "each at most 15" of 15.9 is replaced by that item).

## Adversarial review (2026-12-11)

One fresh read-only reviewer traced every test against the described implementation and the existing code. No blocker. Each finding was checked against the code and the plan before it was accepted; all are written into the text above.

1. **MAJOR, accepted.** An `absent` commit to `replication-runs.json` would have broken most tests of both new files (indices, the 36/35/56 counts, the cost-row order), not one. Both test files now build on a literal `full()`; only `test_the_committed_run_list_is_the_20_runs_of_spec_15_7` reads the file.
2. **MAJOR, accepted.** The two sentence gates were pinned only on their control conditions. Added `test_each_sentence_needs_both_of_its_criteria` (G1 alone, M1 alone, M2 alone) and the matching mutants.
3. **MINOR, accepted.** `budget` is refused for the GRU arm (spec 15.16 item 1), with a test.
4. **MINOR, accepted.** A listed run without a final PyBullet row now stops the table tool for every arm (`check_rows` checks only course ids and duplicates), with a test.
5. **MINOR, accepted.** The case of both cluster runs absent for budget has a test.
6. **MINOR, accepted.** Task 3 names the arm order and the deletion of the Task 1 guard itself.
7. **MINOR, accepted in part.** G1, M1, TOTAL and PAIRED lines are pinned (TOTAL and PAIRED without their interval digits); the `{seeds}` and `{a b c}` formats and the single "not evaluated" line are stated. ROW and GAP stay counted only: they reuse the `render_followup` formats.
8. **MINOR, accepted.** The Task 5 real-file check is restated as it can run locally (no `actor.pt` in the local copies).
9. **MINOR, accepted.** Run sheet: `--score-pool` added to the scoring line (cluster-runsheet.md line 90), the cut-off and PC fallback notes, the `chk2-gru` log path. Open: no pool hash of the main runs is known to be recorded, so the causal-sentence check says so if none is found.
10. **MINOR, accepted.** Port-guard marked not applicable (the script is not in this repo, no port is touched); Task 1 also runs `tests/test_sm_final_part2.py`; the fixture writes `no_success_term: False` for one main-run seed; the W1 "budget" wording is tied to the 4.25 GPU-hour rule in the run sheet.

Still open from the draft: the `sshare` line of the run sheet is not copied from an earlier sheet (none has one); the user types the line used last time and reads the GPU-hours left.
