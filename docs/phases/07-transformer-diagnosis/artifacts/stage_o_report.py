"""T6 step 3: stage O analysis -> stage-o-summary.json (Q1-Q5, Q6, Q6b, O5 rho, S2 h distribution, drop rule).

usage: stage_o_report.py STAGE_O_DIR OUT_JSON [--selftest]
"""
import csv, json, subprocess, sys, tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
L5 = "runs/world-v2-matrix/mixed+mpc-lead5"; TF6 = "runs/phase06/world"
MODELS = ("gru", "tf-small", "tf-large"); SEEDS = (0, 1, 2)
TRAINING = {"gru": L5 + "/seed{s}/training.json", "tf-small": TF6 + "/tf-small/seed{s}/training.json",
            "tf-large": TF6 + "/tf-large/seed{s}/training.json"}


def ranks(x):
    """Average ranks (1-based), ties share the mean rank."""
    x = np.asarray(x, dtype=float); order = np.argsort(x, kind="mergesort"); r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))


def selftest():
    assert abs(spearman([1, 2, 3], [2, 4, 6]) - 1.0) < 1e-12
    assert abs(spearman([1, 2, 3], [6, 4, 2]) + 1.0) < 1e-12
    assert abs(spearman([1, 2, 2, 3], [1, 2, 3, 4]) - 0.9486832980505138) < 1e-12
    x = [3, 1, 4, 1.5, 9]
    assert spearman(x, x[::-1]) != 1.0                      # known-bad: a list against its reversal
    print("selftest ok")


def kmean(run, keys, metric="state_mse"):
    reg = run["strata"]["all"]["regular"]
    return float(np.mean([reg[str(k)][metric] for k in keys]))


def main(d, out):
    d = Path(d); R = {}
    for f in d.glob("*.json"):
        R[f.stem] = json.loads(f.read_text())
    get = lambda m, s, v: R[f"{m}-s{s}-{v}"]
    res = {"code": {k: v["code"] for k, v in R.items()}, "files": len(R)}
    shas = {get(m, s, "subgoal")["std_sha"] for m in MODELS for s in SEEDS}
    res["std_sha_equal"] = len(shas) == 1

    # Q1: k=1 state MSE (subgoal, regular anchors) within 15 % of GRU mean
    k1 = {f"{m}-s{s}": kmean(get(m, s, "subgoal"), [1]) for m in MODELS for s in SEEDS}
    g1 = np.mean([k1[f"gru-s{s}"] for s in SEEDS])
    q1 = {k: v / g1 for k, v in k1.items() if not k.startswith("gru")}
    res["Q1"] = {"gru_mean_k1": g1, "ratio_to_gru_mean": q1, "holds": all(abs(r - 1) <= .15 for r in q1.values())}

    # Q2: tf-small/GRU ratio at k=10 >= 1.15 x ratio at k=1 (descriptive)
    def ratio(m, k):
        return np.mean([kmean(get(m, s, "subgoal"), [k]) for s in SEEDS]) / np.mean([kmean(get("gru", s, "subgoal"), [k]) for s in SEEDS])
    res["Q2"] = {m: {"ratio_k1": ratio(m, 1), "ratio_k10": ratio(m, 10), "growth": ratio(m, 10) / ratio(m, 1)}
                 for m in ("tf-small", "tf-large")}
    res["Q2"]["holds"] = res["Q2"]["tf-small"]["growth"] >= 1.15

    # Q3: keep-5 vs keep-22 (plain subgoal) on k=1..5; gap at k=2..5 larger than at k=1
    q3 = {}
    for m in ("tf-small", "tf-large"):
        for s in SEEDS:
            full, k5 = get(m, s, "subgoal"), get(m, s, "keep5")
            gap1 = kmean(full, [1]) - kmean(k5, [1]); gap25 = kmean(full, [2, 3, 4, 5]) - kmean(k5, [2, 3, 4, 5])
            q3[f"{m}-s{s}"] = {"mse_k1_5_keep22": kmean(full, range(1, 6)), "mse_k1_5_keep5": kmean(k5, range(1, 6)),
                               "gap_k1": gap1, "gap_k2_5": gap25,
                               "pass": kmean(k5, range(1, 6)) < kmean(full, range(1, 6)) and gap25 > gap1}
    res["Q3"] = {"per_seed": q3, "holds": sum(q3[f"tf-small-s{s}"]["pass"] for s in SEEDS) >= 2}

    # Q4: GRU truncated to 22, h>22 anchors, rollout MSE <= 5 % above full at every seed
    q4 = {f"gru-s{s}": get("gru", s, "trunc22")["rollout_mse"]["h_gt_22"]["state"] /
          get("gru", s, "subgoal")["rollout_mse"]["h_gt_22"]["state"] for s in SEEDS}
    res["Q4"] = {"ratio_trunc_over_full": q4, "holds": all(r <= 1.05 for r in q4.values())}

    # Q5: |threshold planner - teacher_refit| larger for every transformer seed than for any GRU seed
    shift = {f"{m}-s{s}": abs(get(m, s, "subgoal")["platt"]["planner"]["threshold"] -
                              get(m, s, "subgoal")["platt"]["teacher_refit"]["threshold"]) for m in MODELS for s in SEEDS}
    gmax = max(shift[f"gru-s{s}"] for s in SEEDS)
    res["Q5"] = {"threshold_shift": shift, "platt": {k: R[k + "-subgoal"]["platt"] for k in shift},
                 "holds": all(v > gmax for k, v in shift.items() if not k.startswith("gru"))}

    # O5 / Q6: Spearman rho against phase 06 arm B successes over nine checkpoints
    succ = json.loads(Path("docs/phases/06-transformer-world-model/artifacts/score.json").read_text())["successes"]
    keys = [(m, s) for m in MODELS for s in SEEDS]
    y = [succ[f"{m}-B"][s] for m, s in keys]
    metrics = {
        "rollout_mse.all.state": [get(m, s, "subgoal")["rollout_mse"]["all"]["state"] for m, s in keys],
        "rollout_mse.all.lidar": [get(m, s, "subgoal")["rollout_mse"]["all"]["lidar"] for m, s in keys],
        "pooled.all.collision_nll": [get(m, s, "subgoal")["pooled"]["all"]["collision_nll"] for m, s in keys],
        "pooled.all.implausible_rate": [get(m, s, "subgoal")["pooled"]["all"]["implausible_rate"] for m, s in keys],
        "best_val_loss": [json.loads(Path(TRAINING[m].format(s=s)).read_text())["best_val_loss"] for m, s in keys],
    }
    rho = {k: spearman(v, y) for k, v in metrics.items()}
    meeting = [k for k in ("rollout_mse.all.state", "rollout_mse.all.lidar", "pooled.all.collision_nll") if rho[k] <= -.6]
    worst = {}
    for k in meeting:
        tf = {f"{m}-s{s}": v for (m, s), v in zip(keys, metrics[k]) if m != "gru"}
        worst[k] = max(tf, key=tf.get)
    res["O5"] = {"successes": dict(zip([f"{m}-s{s}" for m, s in keys], y)), "metrics": metrics, "rho": rho,
                 "state_scale": "one normaliser" if res["std_sha_equal"] else "per-checkpoint scale"}
    res["Q6"] = {"metrics_meeting": meeting, "worst_transformer": worst,
                 "holds": bool(meeting) and rho["best_val_loss"] > -.6 and all(w == "tf-large-s0" for w in worst.values())}

    # Q6b: subgoal > waypoint for every model; transformer/GRU ratio larger in subgoal
    sw = {f"{m}-s{s}": (get(m, s, "subgoal")["rollout_mse"]["all"]["state"], get(m, s, "waypoint")["rollout_mse"]["all"]["state"])
          for m in MODELS for s in SEEDS}
    mean = lambda m, i: np.mean([sw[f"{m}-s{s}"][i] for s in SEEDS])
    rat = {m: {"subgoal": mean(m, 0) / mean("gru", 0), "waypoint": mean(m, 1) / mean("gru", 1)} for m in ("tf-small", "tf-large")}
    res["Q6b"] = {"subgoal_waypoint": sw, "tf_over_gru": rat,
                  "holds": all(a > b for a, b in sw.values()) and all(r["subgoal"] > r["waypoint"] for r in rat.values())}

    # S2: arm B h distribution from phase 06 steps.csv (leg rebuild validated in T3)
    hd = {}
    for m, s in keys:
        src = Path(f"runs/phase06/{m}-seed{s}-B/steps.csv")
        with tempfile.TemporaryDirectory() as t:
            o = Path(t) / "legs.csv"
            subprocess.run([sys.executable, str(S / "legs_from_steps.py"), str(src), str(o)], check=True, capture_output=True)
            rows = list(csv.DictReader(open(o)))
        legmax = defaultdict(int)
        for r in rows:
            legmax[(r["layout_id"], r["leg"])] = max(legmax[(r["layout_id"], r["leg"])], int(r["h"]))
        hd[f"{m}-s{s}"] = {"steps": len(rows), "share_h_gt_22": sum(int(r["h"]) > 22 for r in rows) / len(rows),
                           "share_on_legs_reaching_h_gt_22": sum(legmax[(r["layout_id"], r["leg"])] > 22 for r in rows) / len(rows)}
    res["S2_h_distribution"] = hd

    # Drop rule (spec §4), per tf-small seed
    dr = {}
    for s in SEEDS:
        p = get("tf-small", s, "subgoal")["platt"]
        da, db = abs(p["planner"]["a"] - p["teacher_refit"]["a"]), abs(p["planner"]["b"] - p["teacher_refit"]["b"])
        nll_imp = p["imagined_nll"]["planner"] < .98 * p["imagined_nll"]["teacher_refit"]
        dr[f"tf-small-s{s}"] = {"nll_planner": p["imagined_nll"]["planner"], "nll_teacher_refit": p["imagined_nll"]["teacher_refit"],
                                "delta_a": da, "delta_b": db, "fly": bool(nll_imp or da >= .1 or db >= .25)}
    res["drop_rule"] = {"per_seed": dr, "decision": "fly pcal" if any(v["fly"] for v in dr.values()) else "drop pcal"}
    Path(out).write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q6b"):
        print(q, "holds" if res[q]["holds"] else "fails")
    print("rho", {k: round(v, 3) for k, v in rho.items()})
    print("drop rule:", res["drop_rule"]["decision"])


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main(sys.argv[1], sys.argv[2])
