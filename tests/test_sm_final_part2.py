import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "final_part2", Path(__file__).resolve().parents[1] / "scripts" / "p12r" / "final_part2.py")
fp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fp)

IDS = list(range(1430000, 1430150))
S_T = [4096, 413696, 823296, 4100096]          # ckpt-000000, snap-000100, snap-000200, ckpt-001000
P_T = [98304, 491520, 884736, 4128768]         # the first rollout boundary at or after each S count
NEVER = 4100096 + 4096000                      # 8196096


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def s_run(run, gps):
    """An S run: ckpt-000000, snap-000100, snap-000200, ckpt-001000 with the four gps, in that order."""
    for it, gp, wall in ((0, gps[0], 10.0), (1000, gps[3], 1000.0)):
        put(run / f"ckpt-{it:06d}" / "meta.json",
            {"iteration": it, "transitions": (it + 1) * 4096, "wall_s": wall, "cfg": {"n_envs": 4096}})
        put(run / f"ckpt-{it:06d}" / "score.json", {"gp": [gp], "outcome": ["x"], "gp_mean": gp})
    for it, gp in ((100, gps[1]), (200, gps[2])):
        put(run / f"snap-{it:06d}" / "score.json", {"gp": [gp], "outcome": ["x"], "gp_mean": gp})
    lines = [{"iteration": 100, "wall_s": 99.0}, {"iteration": 110, "wall_s": 111.0},
             {"iteration": 100, "wall_s": 100.5}, {"iteration": 200, "wall_s": 200.5}]
    (run / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines) + "\n", encoding="utf-8")
    for name in ("resume", "ckpt-001000.old", "ckpt-12", "snap-12"):
        (run / name).mkdir()
    put(run / "snap-000300.bak" / "score.json", {"gp_mean": 0.99})


def p_run(run, points, wall_div):
    for t, gp in points:
        put(run / f"ckpt-{t:012d}" / "training.json", {"transitions": t, "wall_s": t / wall_div})
        put(run / f"ckpt-{t:012d}" / "score.json", {"gp": [gp], "outcome": ["x"], "gp_mean": gp})


def psim_run(c, train, gps):
    saves = (("ckpt-n0200000", 200000, 175.0), ("ckpt-n0400000", 400000, 350.0), ("ckpt-final", 2015232, 1700.0))
    for (name, t, wall), gp in zip(saves, gps, strict=True):
        put(c / name / "goal_progress.json", {"ppo+subgoal": {"mean_gp": gp, "episodes": 50}})
        put(train / name / "training.json", {"sim_transitions": t, "wall_seconds": wall})
    put(train / "ckpt-t001" / "training.json", {"sim_transitions": 48160, "wall_seconds": 60.0})
    (c / "notes").mkdir()


MLP = {0: [0.1, 0.92, 0.93, 0.96], 1: [0.1, 0.95, 0.5, 0.97], 2: [0.1, 0.5, 0.91, 0.99]}
GRU = {0: [0.1, 0.2, 0.3, 0.4], 1: [0.1, 0.2, 0.3, 0.4], 2: [0.1, 0.2, 0.3, 0.4]}
PPO = {0: [0.2, 0.3, 0.9, 0.9], 1: [0.2, 0.95, 0.95, 0.95], 2: [0.2, 0.2, 0.2, 0.2]}
PSIM = {0: [0.5, 0.93, 0.95], 1: [0.95, 0.5, 0.95], 2: [0.9, 0.9, 0.1]}
FINALS = {  # (arm, pick) -> pybullet gp per seed
    ("S-mlp", "final"): [0.80, 0.70, 0.95], ("S-mlp", "best_on_c"): [0.90, 0.85, 0.94],
    ("S-mlp", "median_of_last3"): [0.5, 0.5, 0.5],
    ("S-gru", "final"): [0.60, 0.75, 0.90], ("S-gru", "best_on_c"): [0.61, 0.76, 0.91],
    ("S-gru", "median_of_last3"): [0.4, 0.4, 0.4],
    ("P-gpu", "final"): [0.90, 0.91, 0.92], ("P-sim", "final"): [0.95, 0.96, 0.97],
}


def final_rows(gap=0.01):
    rows = []
    for (arm, pick), gps in FINALS.items():
        for seed, gp in enumerate(gps):
            rows.append({"arm": arm, "seed": seed, "pick": pick, "sim": "pybullet", "label": f"L-{pick}",
                         "gp": gp, "lids": IDS})
            if pick == "final":
                rows.append({"arm": arm, "seed": seed, "pick": pick, "sim": "gpusim", "label": f"L-{pick}",
                             "gp": gp + gap, "lids": IDS})
    return rows


def tree(root, mlp=None, ppo=None, rows=None):
    mlp, ppo = mlp or MLP, ppo or PPO
    for s in (0, 1, 2):
        s_run(root / "runs" / f"mlp-s{s}", mlp[s])
        s_run(root / "runs" / f"gru-s{s}", GRU[s])
        g = ppo[s]
        p_run(root / "runs" / f"ppo-s{s}", [(P_T[0], g[0]), (P_T[3], g[3])], 1000.0)
        p_run(root / "runs" / f"ppo-snap-s{s}", list(zip(P_T, g, strict=True)), 500.0)
        psim_run(root / "c" / f"psim-s{s}", root / "train" / f"psim-s{s}", PSIM[s])
        put(root / "select" / f"mlp-s{s}.json",
            {"best_on_c": "ckpt-001000", "final": "ckpt-001000",
             "rows": [{"label": "ckpt-000000", "se": 0.5}, {"label": "ckpt-001000", "se": 0.02 + 0.01 * s}]})
    put(root / "final.json", {"rows": final_rows() if rows is None else rows})
    return root


def build(root):
    return fp.build(root / "runs", root / "select", root / "final.json", root / "c", root / "train")


# ---------------------------------------------------------------- constants
def test_constants_literal():
    assert fp.FINAL_IDS == tuple(range(1430000, 1430150))
    assert len(fp.FINAL_IDS) == 150
    assert fp.THRESHOLDS == (0.90, 0.95)
    assert fp.ONE_SAVE == 4096000
    assert fp.ROLLOUT == 24 * 4096
    assert fp.SEEDS == (0, 1, 2)
    assert fp.ARMS == ("S-mlp", "S-gru", "P-gpu", "P-sim")


# ---------------------------------------------------------------- crossing
@pytest.mark.parametrize("gps, want", [
    ([0.9, 0.9], 0),
    ([0.95, 0.5, 0.9, 0.91, 0.2], 2),
    ([0.5, 0.95], None),             # the last save has no next save
    ([0.95], None),
    ([], None),
    ([0.9, 0.89, 0.9], None),
    ([0.8999, 0.95, 0.95], 1),
    ([0.95, 0.95, 0.95], 0),         # the first such save, not the last
    ([0.5, 0.95, 0.5, 0.95, 0.95], 3),
])
def test_crossing_literal(gps, want):
    assert fp.crossing(gps, 0.90) == want


def test_crossing_uses_the_threshold():
    assert fp.crossing([0.91, 0.92, 0.96, 0.95], 0.95) == 2
    assert fp.crossing([0.91, 0.92, 0.96, 0.94], 0.95) is None


def curve(gps, ts=S_T):
    return [{"transitions": t, "gp": g, "wall_s": t / 10} for t, g in zip(ts, gps, strict=True)]


def test_transitions_to_crossed():
    assert fp.transitions_to(curve([0.1, 0.92, 0.93, 0.96]), 0.90) == {
        "crossed": True, "index": 1, "transitions": 413696, "wall_s": 41369.6}


def test_transitions_to_never_is_last_save_plus_one_k1_save():
    assert fp.transitions_to(curve([0.1, 0.95, 0.5, 0.97]), 0.90) == {
        "crossed": False, "index": None, "transitions": 8196096, "wall_s": None}


# ---------------------------------------------------------------- ordered, merge, align
def test_ordered_sorts_and_refuses_a_repeated_count():
    rows = [{"transitions": 3}, {"transitions": 1}, {"transitions": 2}]
    assert [r["transitions"] for r in fp.ordered(rows)] == [1, 2, 3]
    with pytest.raises(ValueError, match="two saves at 2 transitions"):
        fp.ordered([{"transitions": 2}, {"transitions": 1}, {"transitions": 2}])


def test_merge_orders_and_keeps_the_first_runs_row():
    a = [{"transitions": 10, "gp": 0.5, "wall_s": 1.0}, {"transitions": 40, "gp": 0.7, "wall_s": 4.0}]
    b = [{"transitions": 40, "gp": 0.7, "wall_s": 9.0}, {"transitions": 30, "gp": 0.6, "wall_s": 8.0},
         {"transitions": 50, "gp": 0.8, "wall_s": 7.0}]
    assert fp.merge(a, b) == [a[0], b[1], a[1], b[2]]


def test_merge_refuses_two_scores_at_one_count():
    a = [{"transitions": 40, "gp": 0.7, "wall_s": 4.0}]
    b = [{"transitions": 40, "gp": 0.71, "wall_s": 4.0}]
    with pytest.raises(ValueError, match="disagree at 40 transitions"):
        fp.merge(a, b)


def test_align_literal():
    got = fp.align(curve([0.2, 0.3, 0.9, 0.9], P_T), [823296, 4096, 4100096, 413696])
    assert [r["transitions"] for r in got] == S_T
    assert [r["raw"] for r in got] == P_T
    assert [r["gp"] for r in got] == [0.2, 0.3, 0.9, 0.9]
    assert got[1]["wall_s"] == 49152.0


def test_align_takes_a_save_exactly_on_an_s_count():
    assert fp.align([{"transitions": 4096, "gp": 0.1}], [4096])[0] == {"transitions": 4096, "gp": 0.1, "raw": 4096}


def test_align_refuses_a_save_below_every_s_count():
    with pytest.raises(ValueError, match="matches no S save count"):
        fp.align([{"transitions": 4095, "gp": 0.1}], [4096])


def test_align_refuses_a_save_a_whole_rollout_past_its_s_count():
    assert fp.align([{"transitions": 4096 + 98303, "gp": 0.1}], [4096])[0]["transitions"] == 4096
    with pytest.raises(ValueError, match="matches no S save count"):
        fp.align([{"transitions": 4096 + 98304, "gp": 0.1}], [4096])


# ---------------------------------------------------------------- the prediction rules
def test_verdict3_pass_tie_fail():
    assert fp.verdict3([1, 2, 3], [1, 3, 3]) == "pass"
    assert fp.verdict3([1, 2, 3], [0, 2, 9]) == "tie"
    assert fp.verdict3([1, 4, 4], [1, 3, 9]) == "fail"


def test_verdict3_is_the_median_not_the_mean():
    assert fp.verdict3([1, 2, 100], [3, 3, 3]) == "pass"
    assert fp.verdict3([3, 3, 3], [1, 2, 100]) == "fail"


def test_within_boundary_literal():
    assert 0.1 + 0.2 - 0.2 > 0.1                      # the float case the slack exists for
    assert fp.within(0.1 + 0.2, 0.2, 0.10) is True
    assert fp.within(0.2, 0.1 + 0.2, 0.10) is True
    assert fp.within(0.3, 0.2 - 2e-9, 0.10) is False
    assert fp.within(0.2 - 2e-9, 0.3, 0.10) is False
    assert fp.within(0.5, 0.5, 0.0) is True


def test_prediction2_two_of_three():
    got = fp.prediction2([0.80, 0.70, 0.95], [0.90, 0.85, 0.94])
    assert got == {"within": [True, False, True], "pass": True}
    assert fp.prediction2([0.80, 0.70, 0.80], [0.90, 0.85, 0.94]) == {"within": [True, False, False], "pass": False}
    assert fp.prediction2([0.9, 0.9, 0.9], [0.9, 0.9, 0.9])["pass"] is True
    assert fp.prediction2([0.1, 0.1, 0.1], [0.9, 0.9, 0.9])["pass"] is False


def test_prediction2_counts_a_final_above_best_too():
    assert fp.prediction2([0.99, 0.99, 0.5], [0.80, 0.80, 0.5]) == {"within": [False, False, True], "pass": False}


def test_prediction2_needs_equal_lengths():
    with pytest.raises(ValueError):
        fp.prediction2([0.9, 0.9, 0.9], [0.9, 0.9])


def test_prediction4_literal():
    got = fp.prediction4([0.60, 0.75, 0.90], [0.80, 0.70, 0.95])
    assert got["median_gru"] == 0.75 and got["median_mlp"] == 0.80
    assert got["diff"] == pytest.approx(-0.05, abs=1e-12)
    assert got["pass"] is True


def test_prediction4_is_the_median_and_signed():
    assert fp.prediction4([0.0, 0.75, 0.75], [0.8, 0.8, 0.8])["pass"] is True     # the means differ by 0.30
    up = fp.prediction4([0.95, 0.95, 0.1], [0.8, 0.8, 0.8])
    assert up["diff"] == pytest.approx(0.15, abs=1e-12) and up["pass"] is False
    assert fp.prediction4([0.6, 0.6, 0.9], [0.8, 0.8, 0.8])["pass"] is False


def test_prediction4_boundary():
    assert 0.8 - 0.7 > 0.1
    assert fp.prediction4([0.7, 0.7, 0.7], [0.8, 0.8, 0.8])["pass"] is True
    assert fp.prediction4([0.69, 0.69, 0.69], [0.8, 0.8, 0.8])["pass"] is False


def test_prediction5_lists_the_failures():
    pairs = [("a", 0.90, 0.85), ("b", 0.90, 0.84), ("c", 0.84, 0.90), ("d", 0.85, 0.90), ("e", 0.5, 0.5)]
    assert 0.90 - 0.85 > 0.05
    assert fp.prediction5(pairs) == {"failures": ["b", "c"], "pass": False}
    assert fp.prediction5([pairs[0], pairs[3], pairs[4]]) == {"failures": [], "pass": True}


# ---------------------------------------------------------------- the final-test rows
def test_check_rows_accepts_the_span_and_returns_the_rows():
    rows = final_rows()
    assert fp.check_rows(rows) is rows


def test_check_rows_refuses_another_span():
    rows = final_rows()
    rows[5] = {**rows[5], "lids": list(range(1420000, 1420150))}
    with pytest.raises(ValueError, match="is not on 1430000-1430149"):
        fp.check_rows(rows)
    rows[5] = {**rows[5], "lids": IDS[:-1]}
    with pytest.raises(ValueError, match="is not on 1430000-1430149"):
        fp.check_rows(rows)


def test_check_rows_refuses_a_repeated_key():
    rows = final_rows()
    with pytest.raises(ValueError, match="appears twice"):
        fp.check_rows(rows + [dict(rows[0], gp=0.123)])


def test_check_rows_key_uses_all_four_fields():
    base = {"arm": "S-mlp", "seed": 0, "pick": "final", "sim": "pybullet", "label": "x", "gp": 0.5, "lids": IDS}
    others = [dict(base, arm="S-gru"), dict(base, seed=1), dict(base, pick="best_on_c"), dict(base, sim="gpusim")]
    assert len(fp.check_rows([base] + others)) == 5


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


def test_final_gp_literal_and_missing():
    rows = final_rows()
    assert fp.final_gp(rows, "S-mlp", 1, "best_on_c", "pybullet") == 0.85
    assert fp.final_gp(rows, "S-gru", 2, "final", "gpusim") == pytest.approx(0.91, abs=1e-12)
    assert fp.final_gp(rows, "P-sim", 0, "final", "pybullet") == 0.95
    with pytest.raises(ValueError, match="0 final-test rows"):
        fp.final_gp(rows, "P-gpu", 0, "best_on_c", "pybullet")
    with pytest.raises(ValueError, match="2 final-test rows"):
        fp.final_gp(rows + [rows[0]], rows[0]["arm"], rows[0]["seed"], rows[0]["pick"], rows[0]["sim"])


# ---------------------------------------------------------------- reading the runs
def test_s_curve_literal(tmp_path):
    s_run(tmp_path / "run", MLP[0])
    assert fp.s_curve(tmp_path / "run") == [
        {"label": "ckpt-000000", "transitions": 4096, "gp": 0.1, "wall_s": 10.0},
        {"label": "snap-000100", "transitions": 413696, "gp": 0.92, "wall_s": 100.5},
        {"label": "snap-000200", "transitions": 823296, "gp": 0.93, "wall_s": 200.5},
        {"label": "ckpt-001000", "transitions": 4100096, "gp": 0.96, "wall_s": 1000.0},
    ]


def test_s_curve_snapshot_without_a_log_line_has_no_wall_clock(tmp_path):
    s_run(tmp_path / "run", MLP[0])
    (tmp_path / "run" / "log.jsonl").unlink()
    got = fp.s_curve(tmp_path / "run")
    assert [r["wall_s"] for r in got] == [10.0, None, None, 1000.0]


def test_s_curve_uses_the_runs_own_n_envs(tmp_path):
    s_run(tmp_path / "run", MLP[0])
    for it in (0, 1000):
        put(tmp_path / "run" / f"ckpt-{it:06d}" / "meta.json",
            {"iteration": it, "transitions": (it + 1) * 8, "wall_s": 1.0, "cfg": {"n_envs": 8}})
    assert [r["transitions"] for r in fp.s_curve(tmp_path / "run")] == [8, 808, 1608, 8008]


def test_s_curve_needs_every_snapshot_scored(tmp_path):
    s_run(tmp_path / "run", MLP[0])
    (tmp_path / "run" / "snap-000200" / "score.json").unlink()
    with pytest.raises(FileNotFoundError):
        fp.s_curve(tmp_path / "run")


def test_p_curve_literal(tmp_path):
    p_run(tmp_path / "run", [(4128768, 0.9), (98304, 0.2)], 1000.0)
    (tmp_path / "run" / "ckpt-000123").mkdir()
    (tmp_path / "run" / "ckpt-000000098304.bak").mkdir()
    assert fp.p_curve(tmp_path / "run") == [
        {"label": "ckpt-000000098304", "transitions": 98304, "gp": 0.2, "wall_s": 98.304},
        {"label": "ckpt-000004128768", "transitions": 4128768, "gp": 0.9, "wall_s": 4128.768},
    ]


def test_psim_curve_literal(tmp_path):
    psim_run(tmp_path / "c", tmp_path / "train", PSIM[0])
    assert fp.psim_curve(tmp_path / "c", tmp_path / "train") == [
        {"label": "ckpt-n0200000", "transitions": 200000, "gp": 0.5, "wall_s": 175.0},
        {"label": "ckpt-n0400000", "transitions": 400000, "gp": 0.93, "wall_s": 350.0},
        {"label": "ckpt-final", "transitions": 2015232, "gp": 0.95, "wall_s": 1700.0},
    ]


def test_select_se_is_the_best_on_c_row():
    select = {"best_on_c": "b", "final": "c",
              "rows": [{"label": "a", "se": 0.1}, {"label": "b", "se": 0.2}, {"label": "c", "se": 0.3}]}
    assert fp.select_se(select) == 0.2


# ---------------------------------------------------------------- build
def test_build_prediction3_literal(tmp_path):
    r = build(tree(tmp_path))
    b = r["p3"]["0.9"]
    assert [h["transitions"] for h in b["runs"]["S-mlp"]] == [413696, NEVER, 823296]
    assert [h["crossed"] for h in b["runs"]["S-mlp"]] == [True, False, True]
    assert [h["wall_s"] for h in b["runs"]["S-mlp"]] == [100.5, None, 200.5]
    assert [h["transitions"] for h in b["runs"]["S-gru"]] == [NEVER, NEVER, NEVER]
    assert [h["transitions"] for h in b["runs"]["P-gpu"]] == [823296, 413696, NEVER]
    assert [h["raw"] for h in b["runs"]["P-gpu"]] == [884736, 491520, None]
    assert [h["wall_s"] for h in b["runs"]["P-gpu"]] == [884736 / 500.0, 491520 / 500.0, None]
    assert [h["transitions"] for h in b["runs"]["P-sim"]] == [400000, None, 200000]
    assert [h["wall_s"] for h in b["runs"]["P-sim"]] == [350.0, None, 175.0]
    assert b["median"] == {"S-mlp": 823296, "S-gru": NEVER, "P-gpu": 823296}
    assert b["verdict"] == "tie"
    assert list(r["p3"]) == ["0.9", "0.95"]


def test_build_prediction3_at_095(tmp_path):
    b = build(tree(tmp_path))["p3"]["0.95"]
    assert [h["transitions"] for h in b["runs"]["S-mlp"]] == [NEVER, NEVER, NEVER]
    assert [h["transitions"] for h in b["runs"]["P-gpu"]] == [NEVER, 413696, NEVER]
    assert [h["transitions"] for h in b["runs"]["P-sim"]] == [None, None, None]
    assert b["median"] == {"S-mlp": NEVER, "S-gru": NEVER, "P-gpu": NEVER}
    assert b["verdict"] == "tie"


def test_build_prediction3_pass_and_fail(tmp_path):
    slow = {**PPO, 1: [0.2, 0.2, 0.2, 0.2]}
    assert build(tree(tmp_path / "a", ppo=slow))["p3"]["0.9"]["verdict"] == "pass"
    late = {**MLP, 2: [0.1, 0.5, 0.5, 0.99]}
    assert build(tree(tmp_path / "b", mlp=late))["p3"]["0.9"]["verdict"] == "fail"


def test_build_main_ppo_run_wins_a_shared_count_and_must_agree(tmp_path):
    root = tree(tmp_path)
    r = build(root)
    assert r["p3"]["0.95"]["runs"]["P-gpu"][1]["wall_s"] == 491520 / 500.0   # only the snapshot run has it
    put(root / "runs" / "ppo-s1" / "ckpt-000000491520" / "training.json", {"transitions": 491520, "wall_s": 7.0})
    put(root / "runs" / "ppo-s1" / "ckpt-000000491520" / "score.json", {"gp_mean": 0.95})
    assert build(root)["p3"]["0.95"]["runs"]["P-gpu"][1]["wall_s"] == 7.0
    put(root / "runs" / "ppo-s1" / "ckpt-000000491520" / "score.json", {"gp_mean": 0.94})
    with pytest.raises(ValueError, match="disagree at 491520 transitions"):
        build(root)


def test_build_predictions_2_4_5_literal(tmp_path):
    r = build(tree(tmp_path))
    assert r["span"] == [1430000, 1430149] and r["seeds"] == [0, 1, 2]
    assert r["p2"] == {"within": [True, False, True], "pass": True, "final": [0.80, 0.70, 0.95],
                       "best_on_c": [0.90, 0.85, 0.94], "se": [0.02, 0.03, 0.04]}
    assert r["p4"]["median_gru"] == 0.75 and r["p4"]["median_mlp"] == 0.80 and r["p4"]["pass"] is True
    assert r["p5"]["pass"] is True and r["p5"]["failures"] == []
    assert [p["name"] for p in r["p5"]["pairs"]] == [f"{a} s{s}" for a in fp.ARMS for s in (0, 1, 2)]
    assert r["p5"]["pairs"][7] == {"name": "P-gpu s1", "pybullet": 0.91, "gpusim": 0.91 + 0.01}
    assert r["p3_supported"] is True
    assert len(r["finals"]) == 36
    assert r["finals"][0] == {"arm": "S-mlp", "seed": 0, "pick": "final", "sim": "pybullet", "label": "L-final",
                              "gp": 0.80}


def test_build_prediction5_failure_marks_prediction3_unsupported(tmp_path):
    rows = final_rows()
    for row in rows:
        if (row["arm"], row["seed"], row["sim"]) == ("P-sim", 1, "gpusim"):
            row["gp"] = 0.80
    r = build(tree(tmp_path, rows=rows))
    assert r["p5"]["failures"] == ["P-sim s1"] and r["p5"]["pass"] is False
    assert r["p3_supported"] is False
    assert any("UNSUPPORTED" in line and "PyBullet" in line for line in fp.render(r))


def test_build_refuses_rows_off_the_span(tmp_path):
    rows = final_rows()
    rows[-1]["lids"] = list(range(1420000, 1420150))
    with pytest.raises(ValueError, match="is not on 1430000-1430149"):
        build(tree(tmp_path, rows=rows))


def test_build_needs_every_gpusim_final(tmp_path):
    rows = [r for r in final_rows() if (r["arm"], r["seed"], r["sim"]) != ("P-gpu", 2, "gpusim")]
    with pytest.raises(ValueError, match="0 final-test rows"):
        build(tree(tmp_path, rows=rows))


# ---------------------------------------------------------------- render, main
def test_render_literal_lines(tmp_path):
    lines = fp.render(build(tree(tmp_path)))
    assert lines[0] == "FINAL TEST span 1430000-1430149 (PyBullet unless marked)"
    assert lines[1] == "FLIGHT S-mlp s0 final pybullet L-final gp=0.8000"
    assert sum(1 for x in lines if x.startswith("FLIGHT ")) == 36
    assert "P2 S-mlp s1: final 0.7000 best_on_c 0.8500 within 0.10: False (best_on_c C se 0.0300)" in lines
    assert "P2 no collapse: PASS (2 of 3 seeds within 0.10)" in lines
    assert "P3 0.9 S-mlp s0: crossed transitions 413696 wall_s 100.5" in lines
    assert f"P3 0.9 S-mlp s1: never transitions {NEVER} wall_s None" in lines
    assert "P3 0.9 P-gpu s0: crossed transitions 823296 raw 884736 wall_s 1769.472" in lines
    assert f"P3 0.9 P-gpu s2: never transitions {NEVER} raw None wall_s None" in lines
    assert "P3 0.9 P-sim s1: never transitions None wall_s None" in lines
    assert f"P3 0.9 median transitions: S-mlp 823296 S-gru {NEVER} P-gpu 823296" in lines
    assert "P3 0.9 S-mlp vs P-gpu (the prediction): TIE" in lines
    assert "P3 0.95 S-mlp vs P-gpu (report only): TIE" in lines
    assert "P4 GRU vs MLP: median S-gru 0.7500 - median S-mlp 0.8000 = -0.0500 (limit 0.10): PASS" in lines
    assert "P5 P-sim s2: pybullet 0.9700 gpusim 0.9800 diff -0.0100" in lines
    assert lines[-1] == "P5 sim-to-sim gap (limit 0.05): PASS failures: none"
    assert not any("UNSUPPORTED" in x for x in lines)
    assert sum(1 for x in lines if x.startswith("P3 ")) == 2 * (12 + 2)
    assert sum(1 for x in lines if x.startswith("P5 ")) == 13


def test_render_failures(tmp_path):
    rows = final_rows(gap=0.06)
    for row in rows:
        if row["arm"] == "S-mlp" and row["pick"] == "final" and row["sim"] == "pybullet":
            row["gp"] = 0.2
    mlp = {**MLP, 2: [0.1, 0.5, 0.5, 0.99]}
    lines = fp.render(build(tree(tmp_path, mlp=mlp, rows=rows)))
    assert "P2 no collapse: FAIL (0 of 3 seeds within 0.10)" in lines
    assert "P3 0.9 S-mlp vs P-gpu (the prediction): FAIL" in lines
    assert "P4 GRU vs MLP: median S-gru 0.7500 - median S-mlp 0.2000 = +0.5500 (limit 0.10): FAIL" in lines
    assert lines[-1] == ("P5 sim-to-sim gap (limit 0.05): FAIL failures: S-mlp s0, S-mlp s1, S-mlp s2, "
                         "S-gru s0, S-gru s1, S-gru s2, P-gpu s0, P-gpu s1, P-gpu s2, P-sim s0, P-sim s1, P-sim s2")
    assert lines[-15] == ("P3 GPU-sim result is UNSUPPORTED: prediction 5 failed; rescore prediction 3 on "
                          "PyBullet saves (plan T17, last step)")


def test_main_prints_the_table_and_writes_the_result(tmp_path, capsys):
    root = tree(tmp_path)
    out = root / "report" / "final_part2.json"
    code = fp.main(["--runs", str(root / "runs"), "--select", str(root / "select"),
                    "--final", str(root / "final.json"), "--span", "final", "--psim-c", str(root / "c"),
                    "--psim-train", str(root / "train"), "--out", str(out)])
    assert code == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed == fp.render(build(root))
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(json.dumps(build(root)))


def test_main_without_out_writes_nothing(tmp_path, capsys):
    root = tree(tmp_path)
    before = sorted(p for p in root.rglob("*"))
    assert fp.main(["--runs", str(root / "runs"), "--select", str(root / "select"),
                    "--final", str(root / "final.json"), "--span", "final", "--psim-c", str(root / "c"),
                    "--psim-train", str(root / "train")]) == 0
    assert sorted(p for p in root.rglob("*")) == before
    assert len(capsys.readouterr().out.splitlines()) == 1 + 36 + 4 + 28 + 1 + 13


def test_main_default_psim_directories():
    import argparse
    seen = {}

    def fake(*args):
        seen["args"] = args
        raise argparse.ArgumentError(None, "stop")

    real, fp.build = fp.build, fake
    try:
        with pytest.raises(argparse.ArgumentError):
            fp.main(["--runs", "R", "--select", "S", "--final", "F", "--span", "final"])
    finally:
        fp.build = real
    assert seen["args"] == ("R", "S", "F", "runs/phase12/c", "runs/phase12/train")


def test_the_final_span_needs_runs_and_select(tmp_path):
    with pytest.raises(ValueError, match="--span final needs --runs and --select"):
        fp.main(["--span", "final", "--final", str(tmp_path / "f.json")])
