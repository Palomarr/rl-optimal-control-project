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
