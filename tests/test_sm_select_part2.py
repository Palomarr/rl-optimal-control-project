import importlib.util
import json
import random
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "select_part2", Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "select_part2.py")
sp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sp)

SAVES_76 = [f"ckpt-{i * 1000:06d}" for i in range(75)] + ["ckpt-074999"]


def rows(*pairs):
    return [{"label": label, "gp": gp} for label, gp in pairs]


def test_c_ids_are_the_selection_courses():
    assert sp.C_IDS == tuple(range(1350000, 1350050))


def test_stride_literal():
    assert [sp.stride(n) for n in (321, 76, 20, 21, 1, 40, 41)] == [17, 4, 1, 2, 1, 2, 3]
    with pytest.raises(ValueError):
        sp.stride(0)


def test_flown_76_saves_is_every_fourth_plus_final():
    got = sp.flown(SAVES_76)
    assert len(got) == 20
    assert got[:3] == ["ckpt-000000", "ckpt-004000", "ckpt-008000"]
    assert got[-2:] == ["ckpt-072000", "ckpt-074999"]


def test_flown_sorts_by_iteration_and_ignores_input_order():
    shuffled = SAVES_76[:]
    random.Random(3).shuffle(shuffled)
    assert sp.flown(shuffled) == sp.flown(SAVES_76)


def test_flown_does_not_repeat_a_final_that_is_on_the_stride():
    four = ["ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999"]
    assert sp.flown(four) == four
    labels21 = [f"ckpt-{i * 1000:06d}" for i in range(21)]
    assert sp.flown(labels21) == labels21[::2] and len(sp.flown(labels21)) == 11
    labels41 = [f"ckpt-{i * 1000:06d}" for i in range(41)]
    assert sp.flown(labels41) == labels41[::3] + ["ckpt-040000"] and len(sp.flown(labels41)) == 15


def test_iteration_is_numeric_not_text():
    assert sp.iteration("ckpt-074999") == 74999
    assert sp.flown(["ckpt-100000", "ckpt-20000", "ckpt-3000"]) == ["ckpt-3000", "ckpt-20000", "ckpt-100000"]


def test_best_on_c_takes_the_highest_gp():
    assert sp.best_on_c(rows(("ckpt-000000", 0.1), ("ckpt-004000", 0.93), ("ckpt-008000", 0.6))) == "ckpt-004000"


def test_best_on_c_tie_takes_earliest():
    assert sp.best_on_c(rows(("ckpt-003000", 0.8), ("ckpt-012000", 0.8))) == "ckpt-003000"
    assert sp.best_on_c(rows(("ckpt-012000", 0.8), ("ckpt-003000", 0.8), ("ckpt-000000", 0.5))) == "ckpt-003000"


def test_median_of_last3_excludes_final():
    r = rows(("ckpt-004000", 0.99), ("ckpt-003000", 0.6), ("ckpt-000000", 0.5), ("ckpt-002000", 0.7),
             ("ckpt-001000", 0.2))
    # final = ckpt-004000; the three before it score 0.2, 0.7, 0.6 -> the median 0.6 is ckpt-003000
    # (with the final wrongly included the three would be 0.7, 0.6, 0.99 -> ckpt-002000)
    assert sp.median_of_last3(r) == "ckpt-003000"


def test_median_of_last3_uses_only_the_last_three_before_the_final():
    r = rows(("ckpt-000000", 0.65), ("ckpt-001000", 0.9), ("ckpt-002000", 0.1), ("ckpt-003000", 0.5),
             ("ckpt-004000", 0.0))
    assert sp.median_of_last3(r) == "ckpt-003000"


def test_median_of_last3_tie_takes_the_later_of_two_equal_low_scores():
    r = rows(("ckpt-000000", 0.6), ("ckpt-001000", 0.6), ("ckpt-002000", 0.9), ("ckpt-003000", 0.0))
    assert sp.median_of_last3(r) == "ckpt-001000"


def test_median_of_last3_needs_three_saves_before_the_final():
    with pytest.raises(ValueError):
        sp.median_of_last3(rows(("ckpt-000000", 0.6), ("ckpt-001000", 0.6), ("ckpt-002000", 0.9)))


GP = {"ckpt-000000": (0.1, 0.3), "ckpt-001000": (0.9, 0.7), "ckpt-002000": (0.4, 0.6), "ckpt-002999": (1.0, 0.2),
      "ckpt-000500": (0.0, 0.0), "ckpt-001500": (0.0, 0.0)}


def fake_fly(ckpt_dir, lid):
    gp = GP[Path(ckpt_dir).name][lid - 1350000]
    return {"lid": lid, "gp": gp, "outcome": "success" if gp >= 0.9 else "timeout"}


def make_run(tmp_path, labels):
    run = tmp_path / "run"
    for label in labels:
        (run / label).mkdir(parents=True)
    (run / "snap-000100").mkdir()
    (run / "log.jsonl").write_text("{}\n", encoding="utf-8")
    return run


def test_main_flies_the_stride_saves_and_writes_the_picks(tmp_path, monkeypatch, capsys):
    run = make_run(tmp_path, ["ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999"])
    calls = []
    monkeypatch.setattr(sp, "fly_course", lambda c, lid: calls.append((Path(c).name, lid)) or fake_fly(c, lid))
    out = tmp_path / "o" / "select.json"
    assert sp.main(["--run", str(run), "--out", str(out), "--courses", "1350000,1350001", "--workers", "1"]) == 0
    assert calls == [(label, lid) for label in ("ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999")
                     for lid in (1350000, 1350001)]
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["courses"] == [1350000, 1350001] and d["final"] == "ckpt-002999"
    assert [r["label"] for r in d["rows"]] == ["ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999"]
    assert [r["iteration"] for r in d["rows"]] == [0, 1000, 2000, 2999]
    assert [r["gp"] for r in d["rows"]] == pytest.approx([0.2, 0.8, 0.5, 0.6])
    assert d["rows"][1]["gps"] == [0.9, 0.7] and d["rows"][1]["outcomes"] == ["success", "timeout"]
    assert d["rows"][1]["se"] == pytest.approx(0.1) and d["rows"][3]["se"] == pytest.approx(0.4)
    assert d["best_on_c"] == "ckpt-001000" and d["median_of_last3"] == "ckpt-002000"
    assert "SELECT picks final=ckpt-002999 best_on_c=ckpt-001000 median_of_last3=ckpt-002000" in capsys.readouterr().out


def test_main_resumes_without_flying_finished_saves_again(tmp_path, monkeypatch):
    run = make_run(tmp_path, ["ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999"])
    out = tmp_path / "select.json"
    args = ["--run", str(run), "--out", str(out), "--courses", "1350000,1350001", "--workers", "1"]

    def dies_on_third(c, lid):
        if Path(c).name == "ckpt-002000":
            raise RuntimeError("killed")
        return fake_fly(c, lid)

    monkeypatch.setattr(sp, "fly_course", dies_on_third)
    with pytest.raises(RuntimeError):
        sp.main(args)
    partial = json.loads(out.read_text(encoding="utf-8"))
    assert [r["label"] for r in partial["rows"]] == ["ckpt-000000", "ckpt-001000"] and "best_on_c" not in partial
    calls = []
    monkeypatch.setattr(sp, "fly_course", lambda c, lid: calls.append(Path(c).name) or fake_fly(c, lid))
    assert sp.main(args) == 0
    assert calls == ["ckpt-002000", "ckpt-002000", "ckpt-002999", "ckpt-002999"]
    assert json.loads(out.read_text(encoding="utf-8"))["best_on_c"] == "ckpt-001000"


def test_main_reflies_rows_stored_for_other_courses(tmp_path, monkeypatch):
    run = make_run(tmp_path, ["ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999"])
    out = tmp_path / "select.json"
    monkeypatch.setattr(sp, "fly_course", fake_fly)
    assert sp.main(["--run", str(run), "--out", str(out), "--courses", "1350000,1350001", "--workers", "1"]) == 0
    calls = []
    monkeypatch.setattr(sp, "fly_course", lambda c, lid: calls.append(lid) or fake_fly(c, lid))
    assert sp.main(["--run", str(run), "--out", str(out), "--courses", "1350001,1350000", "--workers", "1"]) == 0
    assert calls == [1350001, 1350000] * 4
    assert json.loads(out.read_text(encoding="utf-8"))["rows"][1]["gps"] == [0.7, 0.9]


def test_main_flies_only_stride_saves_of_a_long_run(tmp_path, monkeypatch):
    labels = [f"ckpt-{i * 1000:06d}" for i in range(41)]
    run = make_run(tmp_path, labels)
    flown = []
    monkeypatch.setattr(sp, "fly_course",
                        lambda c, lid: flown.append(Path(c).name) or {"lid": lid, "gp": 0.5, "outcome": "timeout"})
    out = tmp_path / "select.json"
    assert sp.main(["--run", str(run), "--out", str(out), "--courses", "1350000,1350001", "--workers", "1"]) == 0
    assert flown[::2] == labels[::3] + ["ckpt-040000"]
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["best_on_c"] == "ckpt-000000" and d["median_of_last3"] == "ckpt-036000"


def test_median_of_last3_orders_by_iteration_before_dropping_the_final():
    r = rows(("ckpt-000000", 0.1), ("ckpt-004000", 0.99), ("ckpt-001000", 0.5), ("ckpt-003000", 0.3),
             ("ckpt-002000", 0.9))
    # in iteration order the three before the final score 0.5, 0.9, 0.3 -> the median 0.5 is ckpt-001000
    # (dropping the last LISTED row instead would give 0.99, 0.5, 0.3 -> also 0.5; so check the other order too)
    assert sp.median_of_last3(r) == "ckpt-001000"
    assert sp.median_of_last3(list(reversed(r))) == "ckpt-001000"
    r2 = rows(("ckpt-004000", 0.0), ("ckpt-000000", 0.4), ("ckpt-001000", 0.8), ("ckpt-002000", 0.6),
              ("ckpt-003000", 0.7))
    # by iteration: 0.8, 0.6, 0.7 -> 0.7 = ckpt-003000; by listed order: 0.4, 0.8, 0.6 -> ckpt-002000
    assert sp.median_of_last3(r2) == "ckpt-003000"


def test_main_drops_stored_rows_of_saves_that_are_not_flown(tmp_path, monkeypatch):
    run = make_run(tmp_path, ["ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999"])
    out = tmp_path / "select.json"
    stale = {"label": "ckpt-000500", "iteration": 500, "gp": 0.95, "se": 0.0, "lids": [1350000, 1350001],
             "gps": [0.95, 0.95], "outcomes": ["success", "success"]}
    out.write_text(json.dumps({"run": str(run), "rows": [stale]}), encoding="utf-8")
    monkeypatch.setattr(sp, "fly_course", fake_fly)
    assert sp.main(["--run", str(run), "--out", str(out), "--courses", "1350000,1350001", "--workers", "1"]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert [r["label"] for r in d["rows"]] == ["ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999"]
    assert d["best_on_c"] == "ckpt-001000"


def test_main_default_courses_are_all_of_c(tmp_path, monkeypatch):
    run = make_run(tmp_path, ["ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999"])
    calls = []
    monkeypatch.setattr(sp, "fly_course",
                        lambda c, lid: calls.append(lid) or {"lid": lid, "gp": 0.5, "outcome": "timeout"})
    out = tmp_path / "select.json"
    assert sp.main(["--run", str(run), "--out", str(out), "--workers", "1"]) == 0
    assert calls == list(range(1350000, 1350050)) * 4
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["courses"] == list(range(1350000, 1350050)) and len(d["rows"][0]["gps"]) == 50


def test_fly_course_keeps_the_launch_gate_score_and_drops_the_trajectory(monkeypatch):
    asked = []

    class FakeGate:
        @staticmethod
        def fly_course(ckpt_dir, lid):
            return {"lid": lid, "gp": 0.25, "outcome": "timeout", "traj": [[0.0, 0.0, 1.0]]}

    monkeypatch.setattr(sp, "_load", lambda name, path: asked.append((name, Path(path).name)) or FakeGate)
    assert sp.fly_course("some/ckpt-000000", 1350007) == {"lid": 1350007, "gp": 0.25, "outcome": "timeout"}
    assert asked == [("launch_gate", "launch_gate.py")]


def test_main_prints_the_success_count_of_each_save(tmp_path, monkeypatch, capsys):
    run = make_run(tmp_path, ["ckpt-000000", "ckpt-001000", "ckpt-002000", "ckpt-002999"])
    monkeypatch.setattr(sp, "fly_course", fake_fly)
    out = tmp_path / "select.json"
    assert sp.main(["--run", str(run), "--out", str(out), "--courses", "1350000,1350001", "--workers", "1"]) == 0
    printed = capsys.readouterr().out
    assert "SELECT ckpt-001000 gp=0.8000 se=0.1000 success=1/2" in printed
    assert "SELECT ckpt-000000 gp=0.2000 se=0.1000 success=0/2" in printed
