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
    for want in (("G1 no collapse (final >= best_on_c - 15, 2 of 3 runs): PASS final [140, 141, 142] "
                  "best_on_c [140, 141, 142]"),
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
                 ("SENTENCE cluster causal wording allowed: True; also needs the hardware/pool/image check of "
                  "15.16 item 5 (run sheet)"),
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
    assert next(p["diff"] for p in res["paired"]) == (140 + 141) - (138 + 139)
    lines = fp.render_replication(res)
    assert line in lines and f"ABSENT S-gru-nosucc s2: {why}" in lines
    g_fail = [ln.split(":")[0] for ln in lines if ln.startswith("G") and ": FAIL (a run was stopped" in ln]
    assert g_fail == (["G1", "G2", "G3"] if state == "fail" else [])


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


def test_cost_row_of_a_partly_scored_run(tmp_path):
    run = make_run(tmp_path, "rent-gru-s0-nosucc")
    (run / "snap-000199" / "score.json").unlink()
    got = fp.cost_row(run)
    assert got["0.9"] == "not scored" and got["0.95"] == "not scored"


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
