import importlib.util
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest

P12R = Path(__file__).resolve().parents[1] / "scripts" / "p12r"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, P12R / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ff = _module("final_fly")
fp = _module("final_part2")

S_LABELS = ("ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999")
# seed -> (final, best_on_c, median_of_last3): seed 0 best = final, seed 1 median = best, seed 2 all different
PICKS = {0: ("ckpt-002999", "ckpt-002999", "ckpt-002000"),
         1: ("ckpt-002999", "ckpt-001000", "ckpt-001000"),
         2: ("ckpt-002999", "ckpt-001000", "ckpt-002000")}
P_FINAL = "ckpt-000307200000"
TWO = [1430000, 1430001]


def make_tree(root):
    runs, select, psim = root / "runs", root / "select", root / "psim"
    select.mkdir(parents=True)
    for name in ("mlp", "gru"):
        for s in range(3):
            for label in S_LABELS:
                d = runs / f"{name}-s{s}" / label
                d.mkdir(parents=True)
                (d / "actor.pt").write_bytes(b"")
                (d / "meta.json").write_text("{}", encoding="utf-8")
            final, best, median = PICKS[s]
            (select / f"{name}-s{s}.json").write_text(json.dumps(
                {"final": final, "best_on_c": best, "median_of_last3": median, "rows": []}), encoding="utf-8")
    for s in range(3):
        saves = [(f"ppo-s{s}", P_FINAL), (f"ppo-s{s}", "ckpt-000000098304"), (f"ppo-s{s}", "ckpt-000004096000"),
                 (f"ppo-s{s}", "ckpt-9999999999999"),            # 13 digits: not a save
                 (f"ppo-snap-s{s}", "ckpt-000900000000")]        # the snapshot re-run: not the main run
        for run, label in saves:
            d = runs / run / label
            d.mkdir(parents=True)
            (d / "ppo.zip").write_bytes(b"")
            (d / "vecnormalize.pkl").write_bytes(b"")
        (runs / f"ppo-s{s}" / "ckpt-999999999999").write_text("", encoding="utf-8")  # a file, not a save
        for label in ("ckpt-final", "ckpt-t020"):
            d = psim / f"psim-s{s}" / label
            d.mkdir(parents=True)
            (d / "ppo.zip").write_bytes(b"")
            (d / "vecnormalize.pkl").write_bytes(b"")
    return runs, select, psim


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
    if not request.function.__name__.startswith("test_the_spent_span_is_refused"):
        monkeypatch.setattr(ff, "SPENT", ())


def gp_of(ckpt_dir, lid):
    d = Path(ckpt_dir)
    return ((sum(map(ord, d.parent.name + d.name)) + lid) % 11) / 10


def outcome_of(gp):
    return "success" if gp >= 0.9 else "collision" if gp < 0.2 else "timeout"


def fake_fly(ckpt_dir, lid):
    return {"gp": gp_of(ckpt_dir, lid), "outcome": outcome_of(gp_of(ckpt_dir, lid))}


def fake_score(ckpt_dir, pool, device):
    gps = [1 - gp_of(ckpt_dir, lid) for lid in pool]
    return {"gp": gps, "outcome": [outcome_of(g) for g in gps], "gp_mean": sum(gps) / len(gps)}


def patch_bullet(monkeypatch, calls=None):
    calls = [] if calls is None else calls

    def fly(kind):
        def one(ckpt_dir, lid):
            calls.append((kind, Path(ckpt_dir).parent.name, Path(ckpt_dir).name, lid))
            return fake_fly(ckpt_dir, lid)
        return one

    monkeypatch.setattr(ff, "fly_s", fly("s"))
    monkeypatch.setattr(ff, "fly_ppo", fly("ppo"))
    return calls


def patch_gpusim(monkeypatch, calls=None, pools=None):
    calls = [] if calls is None else calls
    pools = [] if pools is None else pools

    def score(kind):
        def one(ckpt_dir, pool, device):
            calls.append((kind, Path(ckpt_dir).parent.name, Path(ckpt_dir).name, device))
            return fake_score(ckpt_dir, pool, device)
        return one

    monkeypatch.setattr(ff, "score_s", score("s"))
    monkeypatch.setattr(ff, "score_ppo", score("ppo"))
    monkeypatch.setattr(ff, "make_pool", lambda lids: pools.append(list(lids)) or list(lids))
    return calls, pools


def rows_of(root):
    return json.loads((root / "o" / "FINAL.json").read_text(encoding="utf-8"))["rows"]


def key(r):
    return (r["arm"], r["seed"], r["pick"], r["sim"])


def flown_bullet(tmp_path, monkeypatch):
    """A tree whose 24 PyBullet rows are stored (2 courses)."""
    make_tree(tmp_path)
    patch_bullet(monkeypatch)
    assert ff.main(argv(tmp_path, "pybullet")) == 0
    return tmp_path


def test_constants():
    assert ff.FINAL_IDS == tuple(range(1430000, 1430150)) and len(ff.FINAL_IDS) == 150
    assert ff.FOLLOWUP_IDS == tuple(range(1440000, 1440150)) and len(ff.FOLLOWUP_IDS) == 150
    assert ff.SPANS == {"final": ff.FINAL_IDS, "followup": ff.FOLLOWUP_IDS, "replication": ff.REPLICATION_IDS}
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


def test_the_spent_span_is_refused_before_any_file_is_read(tmp_path, monkeypatch):
    calls = patch_bullet(monkeypatch)                      # no make_tree: nothing exists to read
    with pytest.raises(ValueError, match="span final is spent: no new flights on it"):
        ff.main(argv(tmp_path, "pybullet"))
    assert calls == [] and not (tmp_path / "o").exists()


def test_targets_are_the_24_saves_in_flight_order(tmp_path):
    runs, select, psim = make_tree(tmp_path)
    got = ff.targets(runs, select, psim)
    want = [(arm, s, pick, PICKS[s][i], str(runs / f"{name}-s{s}" / PICKS[s][i]), "s")
            for arm, name in (("S-mlp", "mlp"), ("S-gru", "gru")) for s in range(3)
            for i, pick in enumerate(("final", "best_on_c", "median_of_last3"))]
    want += [("P-gpu", s, "final", P_FINAL, str(runs / f"ppo-s{s}" / P_FINAL), "ppo") for s in range(3)]
    want += [("P-sim", s, "final", "ckpt-final", str(psim / f"psim-s{s}" / "ckpt-final"), "ppo") for s in range(3)]
    assert [(t["arm"], t["seed"], t["pick"], t["label"], t["dir"], t["kind"]) for t in got] == want
    assert len(got) == 24


def test_targets_takes_seeds_from_the_argument(tmp_path):
    runs, select, psim = make_tree(tmp_path)
    got = ff.targets(runs, select, psim, seeds=(2,))
    assert [(t["arm"], t["seed"]) for t in got] == [("S-mlp", 2)] * 3 + [("S-gru", 2)] * 3 + [("P-gpu", 2), ("P-sim", 2)]


def test_targets_needs_a_ppo_save(tmp_path):
    runs, select, psim = make_tree(tmp_path)
    for label in (P_FINAL, "ckpt-000000098304", "ckpt-000004096000"):
        (runs / "ppo-s1" / label).rename(runs / "ppo-s1" / ("old-" + label))
    with pytest.raises(ValueError, match="no ckpt-<12 digits> save"):
        ff.targets(runs, select, psim)


@pytest.mark.parametrize("path", ["runs/mlp-s0/ckpt-002000/actor.pt", "runs/gru-s2/ckpt-001000/meta.json",
                                  f"runs/ppo-s1/{P_FINAL}/ppo.zip", f"runs/ppo-s2/{P_FINAL}/vecnormalize.pkl",
                                  "psim/psim-s0/ckpt-final/ppo.zip", "psim/psim-s2/ckpt-final/vecnormalize.pkl"])
def test_targets_refuses_a_save_with_a_missing_file(tmp_path, path):
    runs, select, psim = make_tree(tmp_path)
    (tmp_path / path).unlink()
    with pytest.raises(ValueError, match=f"no {Path(path).name} in"):
        ff.targets(runs, select, psim)


def test_main_refuses_before_any_flight_when_a_save_is_missing(tmp_path, monkeypatch):
    make_tree(tmp_path)
    (tmp_path / "psim" / "psim-s2" / "ckpt-final" / "ppo.zip").unlink()
    calls = patch_bullet(monkeypatch)
    with pytest.raises(ValueError):
        ff.main(argv(tmp_path, "pybullet"))
    assert calls == [] and not (tmp_path / "o" / "FINAL.json").exists()


def test_pybullet_flies_each_save_once_and_writes_24_rows(tmp_path, monkeypatch, capsys):
    runs, select, psim = make_tree(tmp_path)
    calls = patch_bullet(monkeypatch)
    assert ff.main(argv(tmp_path, "pybullet")) == 0
    s_saves = [(f"{name}-s{s}", label) for name in ("mlp", "gru")
               for s, labels in ((0, ("ckpt-002999", "ckpt-002000")), (1, ("ckpt-002999", "ckpt-001000")),
                                 (2, ("ckpt-002999", "ckpt-001000", "ckpt-002000"))) for label in labels]
    want = [("s", run, label, lid) for run, label in s_saves for lid in TWO]
    want += [("ppo", f"ppo-s{s}", P_FINAL, lid) for s in range(3) for lid in TWO]
    want += [("ppo", f"psim-s{s}", "ckpt-final", lid) for s in range(3) for lid in TWO]
    assert calls == want
    rows = rows_of(tmp_path)
    targets = ff.targets(runs, select, psim)
    assert [key(r) for r in rows] == [(t["arm"], t["seed"], t["pick"], "pybullet") for t in targets]
    for r, t in zip(rows, targets, strict=True):
        gps = [gp_of(t["dir"], lid) for lid in TWO]
        assert set(r) == {"arm", "seed", "pick", "sim", "label", "gp", "lids", "gps", "outcomes"}
        assert r["label"] == t["label"] and r["lids"] == TWO
        assert r["gps"] == gps and r["outcomes"] == [outcome_of(g) for g in gps]
        assert r["gp"] == pytest.approx(sum(gps) / 2)
    assert len({tuple(r["gps"]) for r in rows}) > 6  # the fake scores differ between saves
    assert not list((tmp_path / "o").glob("*.tmp"))
    out = capsys.readouterr().out
    first = rows[0]
    assert (f"FINAL S-mlp s0 final pybullet ckpt-002999 gp={first['gp']:.4f} "
            f"success={first['outcomes'].count('success')}/2 (flown)") in out
    assert "FINAL S-mlp s0 best_on_c pybullet ckpt-002999" in out and "(copied from final)" in out
    assert "FINAL S-gru s1 median_of_last3 pybullet ckpt-001000" in out and "(copied from best_on_c)" in out
    assert out.count("(flown)") == 20 and out.count("(copied from") == 4
    assert out.rstrip().splitlines()[-1] == "FINAL pybullet rows 24/24"


def test_success_count_counts_successes(tmp_path, monkeypatch, capsys):
    make_tree(tmp_path)
    monkeypatch.setattr(ff, "fly_s", lambda c, lid: {"gp": 1.0, "outcome": "success"})
    monkeypatch.setattr(ff, "fly_ppo", lambda c, lid: {"gp": 0.5, "outcome": "timeout" if lid % 2 else "success"})
    monkeypatch.setitem(ff.SPANS, "final", (1430000, 1430001, 1430003))
    assert ff.main(argv(tmp_path, "pybullet")) == 0
    out = capsys.readouterr().out
    assert "FINAL S-gru s2 final pybullet ckpt-002999 gp=1.0000 success=3/3 (flown)" in out
    assert f"FINAL P-gpu s0 final pybullet {P_FINAL} gp=0.5000 success=1/3 (flown)" in out


def test_a_copied_row_holds_the_flights_of_the_same_save(tmp_path, monkeypatch):
    flown_bullet(tmp_path, monkeypatch)
    by = {key(r): r for r in rows_of(tmp_path)}
    for arm in ("S-mlp", "S-gru"):
        a, b = by[(arm, 0, "final", "pybullet")], by[(arm, 0, "best_on_c", "pybullet")]
        assert (a["label"], a["gp"], a["gps"], a["outcomes"]) == (b["label"], b["gp"], b["gps"], b["outcomes"])
        a, b = by[(arm, 1, "best_on_c", "pybullet")], by[(arm, 1, "median_of_last3", "pybullet")]
        assert (a["label"], a["gp"], a["gps"], a["outcomes"]) == (b["label"], b["gp"], b["gps"], b["outcomes"])
    # the same label in another run or arm is another save: it is flown, not copied
    assert by[("S-mlp", 0, "final", "pybullet")]["gps"] != by[("S-gru", 0, "final", "pybullet")]["gps"]
    assert by[("S-mlp", 1, "best_on_c", "pybullet")]["gps"] != by[("S-mlp", 2, "best_on_c", "pybullet")]["gps"]


def test_pybullet_continues_a_killed_job_without_flying_a_stored_row_again(tmp_path, monkeypatch):
    make_tree(tmp_path)

    def dies(ckpt_dir, lid):
        if Path(ckpt_dir).name == "ckpt-002000":
            raise RuntimeError("killed")
        return fake_fly(ckpt_dir, lid)

    monkeypatch.setattr(ff, "fly_s", dies)
    with pytest.raises(RuntimeError):
        ff.main(argv(tmp_path, "pybullet"))
    stored = rows_of(tmp_path)
    assert [key(r) for r in stored] == [("S-mlp", 0, "final", "pybullet"), ("S-mlp", 0, "best_on_c", "pybullet")]
    calls = patch_bullet(monkeypatch)
    assert ff.main(argv(tmp_path, "pybullet")) == 0
    assert calls[:2] == [("s", "mlp-s0", "ckpt-002000", 1430000), ("s", "mlp-s0", "ckpt-002000", 1430001)]
    assert ("s", "mlp-s0", "ckpt-002999", 1430000) not in calls
    assert len(calls) == 19 * 2
    rows = rows_of(tmp_path)
    assert rows[:2] == stored and len(rows) == 24
    calls.clear()
    assert ff.main(argv(tmp_path, "pybullet")) == 0
    assert calls == [] and rows_of(tmp_path) == rows


def test_a_stored_row_is_kept_even_if_the_flight_would_now_score_differently(tmp_path, monkeypatch):
    flown_bullet(tmp_path, monkeypatch)
    before = rows_of(tmp_path)
    monkeypatch.setattr(ff, "fly_s", lambda c, lid: {"gp": 0.0, "outcome": "collision"})
    monkeypatch.setattr(ff, "fly_ppo", lambda c, lid: {"gp": 0.0, "outcome": "collision"})
    assert ff.main(argv(tmp_path, "pybullet")) == 0
    assert rows_of(tmp_path) == before


def tamper(root, change):
    path = root / "o" / "FINAL.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    change(rows)
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    return path.read_text(encoding="utf-8")


def refused(root, monkeypatch, sim, match, text):
    calls = patch_bullet(monkeypatch)
    scored, pools = patch_gpusim(monkeypatch)
    with pytest.raises(ValueError, match=match):
        ff.main(argv(root, sim))
    assert calls == [] and scored == [] and pools == []
    assert (root / "o" / "FINAL.json").read_text(encoding="utf-8") == text


@pytest.mark.parametrize("sim", ["pybullet", "gpusim"])
def test_a_stored_row_of_another_save_stops_the_tool(tmp_path, monkeypatch, sim):
    flown_bullet(tmp_path, monkeypatch)
    text = tamper(tmp_path, lambda rows: rows[5].update(label="ckpt-000000"))
    refused(tmp_path, monkeypatch, sim, "is save ckpt-000000, the pick is now ckpt-001000", text)


def test_a_changed_pick_stops_the_tool(tmp_path, monkeypatch):
    flown_bullet(tmp_path, monkeypatch)
    text = (tmp_path / "o" / "FINAL.json").read_text(encoding="utf-8")
    (tmp_path / "select" / "gru-s2.json").write_text(json.dumps(
        {"final": "ckpt-002999", "best_on_c": "ckpt-000000", "median_of_last3": "ckpt-002000"}), encoding="utf-8")
    refused(tmp_path, monkeypatch, "pybullet", "is save ckpt-001000, the pick is now ckpt-000000", text)


@pytest.mark.parametrize("lids", [[1430000, 1430002], [1430001, 1430000], [1430000], [1430000, 1430001, 1430002]])
def test_a_stored_row_on_other_courses_stops_the_tool(tmp_path, monkeypatch, lids):
    flown_bullet(tmp_path, monkeypatch)
    text = tamper(tmp_path, lambda rows: rows[23].update(lids=lids))
    refused(tmp_path, monkeypatch, "pybullet", "other courses", text)


def test_the_courses_of_a_trial_file_do_not_pass_as_the_span(tmp_path, monkeypatch):
    flown_bullet(tmp_path, monkeypatch)
    text = (tmp_path / "o" / "FINAL.json").read_text(encoding="utf-8")
    calls = patch_bullet(monkeypatch)
    monkeypatch.setitem(ff.SPANS, "final", ff.FINAL_IDS)
    with pytest.raises(ValueError, match="other courses"):
        ff.main(argv(tmp_path, "pybullet"))
    assert calls == [] and (tmp_path / "o" / "FINAL.json").read_text(encoding="utf-8") == text


@pytest.mark.parametrize("change", [
    lambda rows: rows[0].update(arm="S-xyz"),
    lambda rows: rows[0].update(seed=3),
    lambda rows: rows[0].update(pick="best"),
    lambda rows: rows[0].update(sim="bullet"),
    lambda rows: rows[20].update(pick="best_on_c"),                      # P-gpu has one pick
    lambda rows: rows.append({**rows[1], "sim": "gpusim"}),              # GPU-sim rows are finals only
])
def test_a_stored_row_that_is_not_a_final_test_row_stops_the_tool(tmp_path, monkeypatch, change):
    flown_bullet(tmp_path, monkeypatch)
    text = tamper(tmp_path, change)
    refused(tmp_path, monkeypatch, "pybullet", "is not a final-test row", text)


def test_a_stored_row_that_appears_twice_stops_the_tool(tmp_path, monkeypatch):
    flown_bullet(tmp_path, monkeypatch)
    text = tamper(tmp_path, lambda rows: rows.append(dict(rows[7])))
    refused(tmp_path, monkeypatch, "pybullet", "appears twice", text)


@pytest.mark.parametrize("index", [0, 1, 8, 17, 18, 23])
def test_gpusim_refuses_until_all_24_pybullet_rows_are_stored(tmp_path, monkeypatch, index):
    flown_bullet(tmp_path, monkeypatch)
    text = tamper(tmp_path, lambda rows: rows.pop(index))
    refused(tmp_path, monkeypatch, "gpusim", "1 of 24 PyBullet rows are missing", text)


def test_gpusim_refuses_when_there_is_no_file(tmp_path, monkeypatch):
    make_tree(tmp_path)
    scored, pools = patch_gpusim(monkeypatch)
    with pytest.raises(ValueError, match="24 of 24 PyBullet rows are missing"):
        ff.main(argv(tmp_path, "gpusim"))
    assert scored == [] and pools == [] and not (tmp_path / "o" / "FINAL.json").exists()


def test_gpusim_flies_the_12_finals_once(tmp_path, monkeypatch, capsys):
    flown_bullet(tmp_path, monkeypatch)
    bullet = rows_of(tmp_path)
    bullet_calls = patch_bullet(monkeypatch)
    scored, pools = patch_gpusim(monkeypatch)
    capsys.readouterr()
    assert ff.main(argv(tmp_path, "gpusim")) == 0
    want = [("s", f"{name}-s{s}", "ckpt-002999", "cuda") for name in ("mlp", "gru") for s in range(3)]
    want += [("ppo", f"ppo-s{s}", P_FINAL, "cuda") for s in range(3)]
    want += [("ppo", f"psim-s{s}", "ckpt-final", "cuda") for s in range(3)]
    assert scored == want and pools == [TWO] and bullet_calls == []
    rows = rows_of(tmp_path)
    assert rows[:24] == bullet and len(rows) == 36
    arms = [(arm, s) for arm in ("S-mlp", "S-gru", "P-gpu", "P-sim") for s in range(3)]
    assert [key(r) for r in rows[24:]] == [(arm, s, "final", "gpusim") for arm, s in arms]
    by = {key(r): r for r in rows}
    for r in rows[24:]:
        twin = by[(r["arm"], r["seed"], "final", "pybullet")]
        assert r["label"] == twin["label"] and r["lids"] == TWO
        assert r["gps"] == pytest.approx([1 - g for g in twin["gps"]])
        assert r["outcomes"] == [outcome_of(g) for g in r["gps"]]
        assert r["gp"] == pytest.approx(sum(r["gps"]) / 2)
        assert set(r) == set(twin)
    out = capsys.readouterr().out
    last = rows[-1]
    assert (f"FINAL P-sim s2 final gpusim ckpt-final gp={last['gp']:.4f} "
            f"success={last['outcomes'].count('success')}/2 (flown)") in out
    assert out.count("(flown)") == 12 and "copied" not in out
    assert out.rstrip().splitlines()[-1] == "FINAL gpusim rows 12/12"
    scored.clear()
    pools.clear()
    assert ff.main(argv(tmp_path, "gpusim")) == 0
    assert scored == [] and pools == [] and rows_of(tmp_path) == rows


def test_gpusim_passes_the_device(tmp_path, monkeypatch):
    flown_bullet(tmp_path, monkeypatch)
    scored, _ = patch_gpusim(monkeypatch)
    assert ff.main(argv(tmp_path, "gpusim", "--device", "cpu")) == 0
    assert {c[3] for c in scored} == {"cpu"} and len(scored) == 12


def test_gpusim_continues_a_killed_job(tmp_path, monkeypatch):
    flown_bullet(tmp_path, monkeypatch)
    scored, pools = patch_gpusim(monkeypatch)

    def dies(ckpt_dir, pool, device):
        if Path(ckpt_dir).parent.name == "mlp-s2":
            raise RuntimeError("killed")
        return fake_score(ckpt_dir, pool, device)

    monkeypatch.setattr(ff, "score_s", dies)
    with pytest.raises(RuntimeError):
        ff.main(argv(tmp_path, "gpusim"))
    stored = rows_of(tmp_path)
    assert [key(r) for r in stored[24:]] == [("S-mlp", 0, "final", "gpusim"), ("S-mlp", 1, "final", "gpusim")]
    scored, pools = patch_gpusim(monkeypatch)
    assert ff.main(argv(tmp_path, "gpusim")) == 0
    assert len(scored) == 10 and scored[0][:3] == ("s", "mlp-s2", "ckpt-002999") and pools == [TWO]
    assert rows_of(tmp_path)[:26] == stored and len(rows_of(tmp_path)) == 36


def test_gpusim_scores_are_stored_as_plain_floats(tmp_path, monkeypatch):
    flown_bullet(tmp_path, monkeypatch)
    patch_gpusim(monkeypatch)

    monkeypatch.setattr(ff, "score_s",
                        lambda c, pool, device: {"gp": (1, 0), "outcome": iter(("success", "timeout"))})
    assert ff.main(argv(tmp_path, "gpusim")) == 0
    row = rows_of(tmp_path)[24]
    assert row["gps"] == [1.0, 0.0] and all(type(g) is float for g in row["gps"])
    assert row["outcomes"] == ["success", "timeout"] and row["gp"] == 0.5


def test_default_courses_are_the_fresh_span_and_the_file_fits_final_part2(tmp_path, monkeypatch):
    make_tree(tmp_path)
    calls = patch_bullet(monkeypatch)
    _, pools = patch_gpusim(monkeypatch)
    assert ff.main(argv(tmp_path, "pybullet")) == 0
    assert len(calls) == 20 * 150
    assert [c[3] for c in calls[:150]] == list(range(1430000, 1430150))
    assert ff.main(argv(tmp_path, "gpusim")) == 0
    assert pools == [list(range(1430000, 1430150))]
    rows = rows_of(tmp_path)
    assert fp.check_rows(rows) == rows and len(rows) == 36
    for arm in fp.ARMS:
        for s in fp.SEEDS:
            for sim in ("pybullet", "gpusim"):
                row = next(r for r in rows if key(r) == (arm, s, "final", sim))
                assert fp.final_gp(rows, arm, s, "final", sim) == row["gp"]
    for pick in ("best_on_c", "median_of_last3"):
        assert fp.final_gp(rows, "S-mlp", 1, pick, "pybullet") == pytest.approx(
            sum(gp_of(tmp_path / "runs" / "mlp-s1" / "ckpt-001000", lid) for lid in ff.FINAL_IDS) / 150)


def test_a_trial_file_is_rejected_by_final_part2(tmp_path, monkeypatch):
    flown_bullet(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        fp.check_rows(rows_of(tmp_path))


def test_default_psim_train_is_the_phase_12_directory(tmp_path, monkeypatch):
    make_tree(tmp_path)
    (tmp_path / "runs" / "phase12").mkdir()
    (tmp_path / "psim").rename(tmp_path / "runs" / "phase12" / "train")
    monkeypatch.chdir(tmp_path)
    calls = patch_bullet(monkeypatch)
    monkeypatch.setitem(ff.SPANS, "final", (1430000,))
    assert ff.main(["--runs", "runs", "--select", "select", "--final", "FINAL.json", "--sim", "pybullet",
                    "--workers", "1", "--span", "final"]) == 0
    assert calls[-3:] == [("ppo", f"psim-s{s}", "ckpt-final", 1430000) for s in range(3)]


def test_sim_must_be_pybullet_or_gpusim(tmp_path):
    make_tree(tmp_path)
    with pytest.raises(SystemExit):
        ff.main(argv(tmp_path, "bullet"))
    with pytest.raises(SystemExit):
        ff.main([a for a in argv(tmp_path, "pybullet") if a not in ("--sim", "pybullet")])


def test_workers_are_passed_to_the_flights_and_capped_by_the_courses(tmp_path, monkeypatch):
    make_tree(tmp_path)
    seen = []

    def fake_flights(kind, ckpt_dir, lids, workers):
        seen.append((kind, Path(ckpt_dir).name, list(lids), workers))
        return [fake_fly(ckpt_dir, lid) for lid in lids]

    monkeypatch.setattr(ff, "flights", fake_flights)
    base = ["--runs", str(tmp_path / "runs"), "--select", str(tmp_path / "select"),
            "--psim-train", str(tmp_path / "psim"), "--sim", "pybullet", "--span", "final"]
    assert ff.main([*base, "--final", str(tmp_path / "a.json")]) == 0
    assert len(seen) == 20 and {s[3] for s in seen} == {24} and seen[0][2] == list(ff.FINAL_IDS)
    assert seen[0][:2] == ("s", "ckpt-002999") and seen[-1][:2] == ("ppo", "ckpt-final")
    seen.clear()
    assert ff.main([*base, "--final", str(tmp_path / "b.json"), "--workers", "4"]) == 0
    assert {s[3] for s in seen} == {4}
    seen.clear()
    monkeypatch.setitem(ff.SPANS, "final", (1430000, 1430001, 1430002))
    assert ff.main([*base, "--final", str(tmp_path / "c.json")]) == 0
    assert {s[3] for s in seen} == {3}


def test_flights_one_worker_flies_in_course_order_by_kind(monkeypatch):
    calls = patch_bullet(monkeypatch)
    got = ff.flights("s", "r/mlp-s0/ckpt-000000", [5, 3, 4], 1)
    assert calls == [("s", "mlp-s0", "ckpt-000000", lid) for lid in (5, 3, 4)]
    assert got == [fake_fly("r/mlp-s0/ckpt-000000", lid) for lid in (5, 3, 4)]
    calls.clear()
    ff.flights("ppo", "r/ppo-s0/ckpt-000000000001", [7], 0)
    assert calls == [("ppo", "ppo-s0", "ckpt-000000000001", 7)]


def test_flights_many_workers_use_a_spawn_pool_one_course_per_task(monkeypatch):
    calls = patch_bullet(monkeypatch)
    seen = []

    class FakePool:
        def __init__(self, n):
            seen.append(("pool", n))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            seen.append(("closed",))

        def map(self, fn, jobs, chunksize=None):
            seen.append(("map", chunksize))
            return [fn(job) for job in jobs]

    monkeypatch.setattr(ff.mp, "get_context", lambda method: seen.append(("context", method)) or
                        SimpleNamespace(Pool=FakePool))
    got = ff.flights("ppo", "r/psim-s1/ckpt-final", [8, 9], 3)
    assert seen == [("context", "spawn"), ("pool", 3), ("map", 1), ("closed",)]
    assert calls == [("ppo", "psim-s1", "ckpt-final", 8), ("ppo", "psim-s1", "ckpt-final", 9)]
    assert got == [fake_fly("r/psim-s1/ckpt-final", lid) for lid in (8, 9)]


def test_fly_s_keeps_the_launch_gate_score_and_drops_the_rest(monkeypatch):
    asked = []

    class FakeGate:
        @staticmethod
        def fly_course(ckpt_dir, lid):
            asked.append((ckpt_dir, lid))
            return {"lid": lid, "gp": 1, "outcome": "success", "trajectory": [[0, 0, 0]], "start": 1, "goals": 2}

    monkeypatch.setattr(ff, "_load", lambda name, path: asked.append((name, Path(path).name)) or FakeGate)
    got = ff.fly_s("some/ckpt-000000", 1430007)
    assert got == {"gp": 1.0, "outcome": "success"} and type(got["gp"]) is float
    assert asked == [("launch_gate", "launch_gate.py"), ("some/ckpt-000000", 1430007)]


def test_fly_ppo_flies_one_course_through_fly_bullet(monkeypatch):
    import numpy as np
    import torch

    from dreamnav.gpusim import gate, reference

    seen = []
    monkeypatch.setattr(torch, "set_num_threads", lambda n: seen.append(("threads", n)))
    monkeypatch.setattr(reference, "ppo_policy_fn", lambda d: seen.append(("policy", d)) or "POLICY")

    def fake_bullet(policy, layout_ids, config):
        seen.append(("fly", policy, list(layout_ids), config.scenario))
        return [{"outcome": "timeout", "gp": np.float32(0.25), "pos10": [1, 2, 3]}, {"outcome": "x", "gp": 9.0}]

    monkeypatch.setattr(gate, "fly_bullet", fake_bullet)
    got = ff.fly_ppo("some/ckpt-final", 1430009)
    assert got == {"gp": 0.25, "outcome": "timeout"} and type(got["gp"]) is float
    assert seen == [("threads", 1), ("policy", "some/ckpt-final"), ("fly", "POLICY", [1430009], "challenge")]


def test_make_pool_builds_the_pool_of_the_courses_in_order(monkeypatch):
    import torch

    from dreamnav.gpusim import layout_pool

    asked = []

    def fake_build(ids):
        asked.append(ids)
        return SimpleNamespace(ids=torch.tensor(ids, dtype=torch.int64))

    monkeypatch.setattr(layout_pool, "build_pool", fake_build)
    pool = ff.make_pool((1430002, 1430000))
    assert asked == [[1430002, 1430000]] and type(asked[0]) is list
    assert pool.ids.tolist() == [1430002, 1430000]
    monkeypatch.setattr(layout_pool, "build_pool",
                        lambda ids: SimpleNamespace(ids=torch.tensor(sorted(ids), dtype=torch.int64)))
    with pytest.raises(ValueError, match="not in course order"):
        ff.make_pool([1430002, 1430000])


def test_score_s_scores_the_saved_actor_in_the_dtype_of_the_run(tmp_path, monkeypatch):
    import torch

    from dreamnav.supermimic import runner
    from dreamnav.supermimic.nets import MultiEncoderAE

    torch.manual_seed(5)
    saved = MultiEncoderAE(hidden=(8, 6))
    torch.save(saved.state_dict(), tmp_path / "actor.pt")
    (tmp_path / "meta.json").write_text(json.dumps({"cfg": {"actor_hidden": [8, 6], "dtype": "float64"}}),
                                        encoding="utf-8")
    seen = []
    monkeypatch.setattr(runner, "score_actor", lambda *args: seen.append(args) or {"gp": [0.5]})
    assert ff.score_s(str(tmp_path), "POOL", "cpu") == {"gp": [0.5]}
    (actor, pool, config, dtype, device), = seen
    assert isinstance(actor, MultiEncoderAE) and not actor.training
    state = actor.state_dict()
    assert all(torch.equal(state[k], v) for k, v in saved.state_dict().items()) and len(state) > 4
    assert pool == "POOL" and config.scenario == "challenge"
    assert dtype is torch.float64 and device == torch.device("cpu") and isinstance(device, torch.device)
    (tmp_path / "meta.json").write_text(json.dumps({"cfg": {"actor_hidden": [8, 6], "dtype": "float32"}}),
                                        encoding="utf-8")
    ff.score_s(str(tmp_path), "POOL", "cpu")
    assert seen[-1][3] is torch.float32


def test_score_ppo_scores_the_saved_policy_in_float32_on_its_device(tmp_path, monkeypatch):
    import torch
    from stable_baselines3 import PPO

    from dreamnav.supermimic import ppo_gpu, runner

    with open(tmp_path / "vecnormalize.pkl", "wb") as f:
        pickle.dump({"tag": 7}, f)
    seen = []
    fake_ppo = SimpleNamespace(device="PPO-DEVICE")
    monkeypatch.setattr(PPO, "load", staticmethod(lambda path, device=None: seen.append((path, device)) or fake_ppo))
    monkeypatch.setattr(ppo_gpu, "ppo_actor", lambda ppo, norm: ("ACTOR", ppo, norm))
    monkeypatch.setattr(runner, "score_actor", lambda *args: seen.append(args) or {"gp": [0.75]})
    assert ff.score_ppo(str(tmp_path), "POOL", "cuda:1") == {"gp": [0.75]}
    assert seen[0] == (tmp_path / "ppo.zip", "cuda:1")
    actor, pool, config, dtype, device = seen[1]
    assert actor == ("ACTOR", fake_ppo, {"tag": 7})
    assert pool == "POOL" and config.scenario == "challenge"
    assert dtype is torch.float32 and device == "PPO-DEVICE"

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


def test_stamp_meta_refuses_a_file_of_another_span():
    with pytest.raises(ValueError, match="the file is of span final"):
        ff.stamp_meta({"span": "final"}, True, "followup", "pybullet", {"commit": "c"})
    assert ff.stamp_meta({"span": "followup"}, True, "followup", "pybullet", {"commit": "c"}) == {
        "span": "followup", "pybullet": {"commit": "c"}}


def test_a_followup_file_is_refused_on_another_span(tmp_path, monkeypatch):
    calls = followup_flown(tmp_path, monkeypatch)
    before = (tmp_path / "o" / "FINAL.json").read_bytes()
    del calls[:]
    with pytest.raises(ValueError, match="the file is of span followup"):
        ff.main(argv(tmp_path, "pybullet"))
    assert calls == [] and (tmp_path / "o" / "FINAL.json").read_bytes() == before
