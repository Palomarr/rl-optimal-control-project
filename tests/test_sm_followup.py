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


# --- added with the Task 6 mutants (each one kills a mutant the tests above let through) ---


def swap(rows, new):
    """rows with the row of new's (arm, seed, pick, sim) replaced by new."""
    key = (new["arm"], new["seed"], new["pick"], new["sim"])
    hit = [i for i, r in enumerate(rows) if (r["arm"], r["seed"], r["pick"], r["sim"]) == key]
    assert len(hit) == 1
    rows[hit[0]] = new
    return rows


def test_tally_refuses_lids_of_another_length():
    r = row("S-mlp", 0, "final", success=10)
    r["lids"] = r["lids"][:-1]
    with pytest.raises(ValueError, match="has 150 gps for 150 outcomes"):
        fp.tally(r)


def test_f1_needs_as_many_bests_as_finals():
    with pytest.raises(ValueError):
        fp.f1([135, 100, 150], [150, 116], 2)


def test_f3_has_no_upper_limit():
    assert fp.f3(452, 406, 45) == {"diff": 46, "pass": True}


def test_parked_flights_are_not_successes_in_the_verdicts(tmp_path):
    rows = followup_rows(variant=((90, 90), (90, 90), (90, 90)), gpusim=False)
    for s in range(3):
        swap(rows, row("S-mlp-nosucc", s, "final", success=90, parked=50, label="ckpt-074999"))
    r = built(tmp_path, rows)
    assert r["three"]["final"] == [90, 90, 90] and r["three"]["f2"] == {"total": 270, "pass": False}
    assert r["totals"]["S-mlp-nosucc"]["success"] == 270


def test_f1_reads_the_best_on_c_rows_not_the_median_rows(tmp_path):
    rows = followup_rows(variant=((100, 140), (100, 140), (100, 140)), gpusim=False)
    for s in range(3):
        swap(rows, row("S-mlp-nosucc", s, "median_of_last3", success=100))
    r = built(tmp_path, rows)
    assert r["three"]["best_on_c"] == [140, 140, 140]
    assert r["three"]["f1"] == {"ok": [False, False, False], "pass": False}


def test_the_sentence_needs_f1(tmp_path):
    r = built(tmp_path, followup_rows(variant=((120, 140), (120, 140), (120, 120))))
    assert r["three"]["f1"]["pass"] is False and r["three"]["f2"]["pass"] is True
    assert r["control"]["reading"] == "collapse repeated" and r["sentence"] is False


def test_the_sentence_needs_f2(tmp_path):
    r = built(tmp_path, followup_rows(variant=((110, 110), (110, 110), (110, 110))))
    assert r["three"]["f1"]["pass"] is True and r["three"]["f2"] == {"total": 330, "pass": False}
    assert r["control"]["reading"] == "collapse repeated" and r["sentence"] is False


def test_the_two_seed_reading_can_disagree_on_f1_alone(tmp_path):
    # seed 2 drops by 20: 2 of 3 runs hold (three-seed F1 passes), 1 of 2 holds (two-seed F1 fails)
    r = built(tmp_path, followup_rows(variant=((140, 140), (140, 140), (120, 140))))
    assert r["three"]["f1"]["pass"] is True and r["two"]["f1"]["pass"] is False
    assert r["three"]["f2"]["pass"] is True and r["two"]["f2"]["pass"] is True
    assert r["three"]["f3"]["pass"] is True and r["two"]["f3"]["pass"] is True
    assert r["depends_on_seed0"] is True


def test_the_two_seed_reading_can_disagree_on_f3_alone(tmp_path):
    # three-seed: 400 >= 400 - 45; two-seed: 250 < 300 - 30
    r = built(tmp_path, followup_rows(variant=((150, 150), (125, 125), (125, 125)), pgpu=(100, 150, 150)))
    assert r["three"]["f3"] == {"diff": 0, "pass": True} and r["two"]["f3"] == {"diff": -50, "pass": False}
    assert r["three"]["f1"]["pass"] is True and r["two"]["f1"]["pass"] is True
    assert r["three"]["f2"]["pass"] is True and r["two"]["f2"]["pass"] is True
    assert r["depends_on_seed0"] is True


def test_the_gap_takes_only_final_rows_with_a_pybullet_partner(tmp_path):
    rows = followup_rows()
    rows.append(row("S-mlp-nosucc", 0, "best_on_c", sim="gpusim", success=100))   # not a final row
    rows.append(row("S-gru", 0, "final", sim="gpusim", success=100))              # no PyBullet partner
    r = built(tmp_path, rows)
    assert len(r["gap"]) == 12 and r["gap"][0]["within"] is True
    assert not any(g["name"].startswith("S-gru") for g in r["gap"])


def test_the_gap_limit_is_0_05(tmp_path):
    rows = swap(followup_rows(), row("S-mlp-nosucc", 0, "final", sim="gpusim", success=100))
    g = built(tmp_path, rows)["gap"][0]
    assert g["name"] == "S-mlp-nosucc s0" and g["success_gpusim"] == 100
    assert g["pybullet"] - g["gpusim"] == pytest.approx(20 / 150) and g["within"] is False


def test_main_followup_passes_the_runs_and_the_run_list(tmp_path, capsys):
    for i, gp in ((0, 0.5), (1, 0.92), (2, 0.93)):
        d = tmp_path / "runs" / "rent-mlp-s0-nosucc" / f"ckpt-00{i}000"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps(
            {"cfg": {"n_envs": 4096}, "transitions": (i + 1) * 4096000, "wall_s": 10.0 * i}), encoding="utf-8")
        (d / "score.json").write_text(json.dumps({"gp_mean": gp}), encoding="utf-8")
    entry = {"arm": "S-mlp-nosucc", "seed": 0, "kind": "s", "root": "runs", "run": "rent-mlp-s0-nosucc",
             "labels": "select"}
    (tmp_path / "list.json").write_text(json.dumps({"rows": [entry]}), encoding="utf-8")
    (tmp_path / "F.json").write_text(json.dumps({"rows": followup_rows()}), encoding="utf-8")
    assert fp.main(["--span", "followup", "--final", str(tmp_path / "F.json"), "--runs", str(tmp_path / "runs"),
                    "--run-list", str(tmp_path / "list.json")]) == 0
    assert "CURVE rent-mlp-s0-nosucc 0.9: crossed transitions 8192000 wall_s 10.0" in capsys.readouterr().out
