#!/usr/bin/env bash
# Phase 12r Part 2 T17 final_part2 mutants (Claude). Each mutant must turn at least one test red. Run from Git Bash.
# MUT_ROOT=<dir holding scripts/p12r/final_part2.py, tests/test_sm_final_part2.py and tests/test_sm_followup.py> runs it on a copy outside the repo.
REPO="C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
cd "${MUT_ROOT:-$REPO}" || exit 2
M=scripts/p12r/final_part2.py
T="tests/test_sm_final_part2.py tests/test_sm_followup.py"
KD=$(mktemp -d); cp "$M" "$KD/m.py"
restore() { cp "$KD/m.py" "$M"; }
trap 'restore; rm -rf "$KD"' EXIT
PT() {
  if [ -n "$MUT_ROOT" ]; then
    MSYS_NO_PATHCONV=1 wsl -e bash -lc "cd '$(wsl -e wslpath -a "$(pwd -W)")' && /home/palomar/venvs/dreamnav/bin/python -m pytest -p no:cacheprovider $*" 2>&1
  else
    MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' $*" 2>&1
  fi
}
fail=0
apply() {  # file old new [old new ...]: fixed strings, each must occur exactly once when applied
  python - "$@" <<'PY'
import sys
p, pairs = sys.argv[1], sys.argv[2:]
s = open(p, encoding="utf-8", newline="").read()
for old, new in zip(pairs[::2], pairs[1::2]):
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="").write(s)
PY
}
mutant() {  # name, old, new [old new ...]
  local name=$1; shift
  restore
  apply "$M" "$@" || { echo "MUTANT $name: pattern not found exactly once"; fail=1; return; }
  out=$(PT "$T" | grep -E "^FAILED|^ERROR| passed| failed")
  if echo "$out" | grep -qE "^FAILED|^ERROR"; then echo "killed   $name -> $(echo "$out" | grep -cE '^FAILED|^ERROR') red"
  else echo "SURVIVED $name"; fail=1; fi
}
mutant ids_old_span      'range(1430000, 1430150)' 'range(1420000, 1420150)'
mutant thresholds        'THRESHOLDS = (0.90, 0.95)' 'THRESHOLDS = (0.90, 0.96)'
mutant one_save          'ONE_SAVE = 4_096_000' 'ONE_SAVE = 409_600'
mutant rollout           'ROLLOUT = 98_304' 'ROLLOUT = 98_305'
mutant tol_zero          'TOL = 1e-9 ' 'TOL = 0.0 '
mutant tol_big           'TOL = 1e-9 ' 'TOL = 1e-2 '
mutant s_ckpt_digits     'S_CKPT = re.compile(r"ckpt-\d{6}")' 'S_CKPT = re.compile(r"ckpt-\d+")'
mutant s_snap_digits     'S_SNAP = re.compile(r"snap-\d{6}")' 'S_SNAP = re.compile(r"snap-\d+")'
mutant p_ckpt_digits     'P_CKPT = re.compile(r"ckpt-\d{12}")' 'P_CKPT = re.compile(r"ckpt-\d+")'
mutant cross_or          'if gps[i] >= thr and gps[i + 1] >= thr:' 'if gps[i] >= thr or gps[i + 1] >= thr:'
mutant cross_gt          'if gps[i] >= thr and' 'if gps[i] > thr and'
mutant cross_next_gt     'and gps[i + 1] >= thr:' 'and gps[i + 1] > thr:'
mutant cross_single      'if gps[i] >= thr and gps[i + 1] >= thr:' 'if gps[i] >= thr:'
mutant cross_range       'for i in range(len(gps) - 1):' 'for i in range(len(gps)):'
mutant never_no_save     'curve[-1]["transitions"] + ONE_SAVE' 'curve[-1]["transitions"]'
mutant never_first       'curve[-1]["transitions"] + ONE_SAVE' 'curve[0]["transitions"] + ONE_SAVE'
mutant crossed_wall      '"wall_s": curve[i]["wall_s"]}' '"wall_s": None}'
mutant crossed_next      '"index": i, "transitions": curve[i]["transitions"]' '"index": i, "transitions": curve[i + 1]["transitions"]'
mutant crossed_index     '{"crossed": True, "index": i,' '{"crossed": True, "index": 0,'
mutant ordered_nosort    'out = sorted(rows, key=lambda r: r["transitions"])' 'out = list(rows)'
mutant ordered_nodup     'if a["transitions"] == b["transitions"]:' 'if False:'
mutant merge_b_wins      'out = {r["transitions"]: r for r in a}
    for r in b:' 'out = {r["transitions"]: r for r in b}
    for r in a:'
mutant merge_no_check    'elif out[r["transitions"]]["gp"] != r["gp"]:' 'elif False:'
mutant merge_unsorted    'return [out[t] for t in sorted(out)]' 'return list(out.values())'
mutant align_min         'out.append({**r, "transitions": max(below),' 'out.append({**r, "transitions": min(below),'
mutant align_lt          'below = [g for g in grid if g <= r["transitions"]]' 'below = [g for g in grid if g < r["transitions"]]'
mutant align_no_rollout  'if not below or r["transitions"] - max(below) >= ROLLOUT:' 'if not below:'
mutant align_rollout_gt  'max(below) >= ROLLOUT:' 'max(below) > ROLLOUT:'
mutant align_raw         '"raw": r["transitions"]})' '"raw": max(below)})'
mutant v3_mean           'ms, mp = statistics.median(s), statistics.median(p)' 'ms, mp = statistics.mean(s), statistics.mean(p)'
mutant v3_le             'return "pass" if ms < mp else' 'return "pass" if ms <= mp else'
mutant v3_swap           'return "pass" if ms < mp else' 'return "pass" if mp < ms else'
mutant v3_no_tie         '"tie" if ms == mp else "fail"' '"fail" if ms == mp else "fail"'
mutant within_signed     'return abs(a - b) <= limit + TOL' 'return (a - b) <= limit + TOL'
mutant within_strict     'return abs(a - b) <= limit + TOL' 'return abs(a - b) < limit'
mutant p2_limit          'ok = [within(f, b, 0.10) for' 'ok = [within(f, b, 0.15) for'
mutant p2_three          '"pass": sum(ok) >= 2}' '"pass": sum(ok) >= 3}'
mutant p2_one            '"pass": sum(ok) >= 2}' '"pass": sum(ok) >= 1}'
mutant p2_not_strict     'ok = [within(f, b, 0.10) for f, b in zip(finals, bests, strict=True)]' 'ok = [within(f, b, 0.10) for f, b in zip(finals, bests)]'
mutant p4_mean           'mg, mm = statistics.median(gru), statistics.median(mlp)' 'mg, mm = statistics.mean(gru), statistics.mean(mlp)'
mutant p4_sign           '"diff": mg - mm,' '"diff": mm - mg,'
mutant p4_limit_low      '"pass": within(mg, mm, 0.10)}' '"pass": within(mg, mm, 0.05)}'
mutant p4_limit_high     '"pass": within(mg, mm, 0.10)}' '"pass": within(mg, mm, 0.20)}'
mutant p5_limit_high     'if not within(pb, gs, 0.05)]' 'if not within(pb, gs, 0.10)]'
mutant p5_limit_low      'if not within(pb, gs, 0.05)]' 'if not within(pb, gs, 0.04)]'
mutant p5_pass_true      '"pass": not failures}' '"pass": True}'
mutant rows_no_span      'if list(r["lids"]) != list(lids):' 'if False:'
mutant rows_len_only     'if list(r["lids"]) != list(lids):' 'if len(r["lids"]) != len(lids):'
mutant rows_no_dup       'if key in seen:' 'if False:'
mutant rows_key3         'key = (r["arm"], r["seed"], r["pick"], r["sim"])' 'key = (r["arm"], r["seed"], r["pick"])'
mutant final_gp_many     'if len(hit) != 1:
        raise ValueError(f"{len(hit)} final-test rows' 'if len(hit) < 1:
        raise ValueError(f"{len(hit)} final-test rows'
mutant final_gp_nosim    'if (r["arm"], r["seed"], r["pick"], r["sim"]) == (arm, seed, pick, sim)]' 'if (r["arm"], r["seed"], r["pick"], sim) == (arm, seed, pick, sim)]'
mutant s_log_first       'walls[entry["iteration"]] = entry["wall_s"]' 'walls.setdefault(entry["iteration"], entry["wall_s"])'
mutant s_ckpt_match      'if S_CKPT.fullmatch(d.name):' 'if S_CKPT.match(d.name):'
mutant s_snap_match      'if S_SNAP.fullmatch(d.name):' 'if S_SNAP.match(d.name):'
mutant s_snap_it         '"transitions": (it + 1) * n_envs,' '"transitions": it * n_envs,'
mutant s_ckpt_wall       '"wall_s": meta["wall_s"]})' '"wall_s": None})'
mutant s_snap_wall       '"wall_s": walls.get(it)})' '"wall_s": None})'
mutant p_match           'if P_CKPT.fullmatch(d.name):' 'if P_CKPT.match(d.name):'
mutant p_wall            '"wall_s": t["wall_s"]})' '"wall_s": None})'
mutant psim_any_dir      'if (d / "goal_progress.json").is_file():' 'if d.is_dir():'
mutant psim_wall         '"wall_s": t["wall_seconds"]})' '"wall_s": None})'
mutant select_se_final   'if r["label"] == select["best_on_c"]))' 'if r["label"] == select["final"]))'
mutant build_merge_order 'align(merge(p_curve(runs / f"ppo-s{s}"), p_curve(runs / f"ppo-snap-s{s}")), grid)' 'align(merge(p_curve(runs / f"ppo-snap-s{s}"), p_curve(runs / f"ppo-s{s}")), grid)'
mutant build_raw         'hit["raw"] = c[hit["index"]]["raw"] if' 'hit["raw"] = c[hit["index"]]["transitions"] if'
mutant build_median_min  'statistics.median(h["transitions"] for h in hits)' 'min(h["transitions"] for h in hits)'
mutant build_psim_never  'hit["transitions"] = None  # reported' 'pass  # reported'
mutant build_v3_s_arm    '"verdict": verdict3([h["transitions"] for h in per["S-mlp"]],' '"verdict": verdict3([h["transitions"] for h in per["S-gru"]],'
mutant build_v3_p_arm    '[h["transitions"] for h in per["P-gpu"]])}' '[h["transitions"] for h in per["S-gru"]])}'
mutant build_p2_pick     'p2 = prediction2(gps("S-mlp", "final", "pybullet"), gps("S-mlp", "best_on_c", "pybullet"))' 'p2 = prediction2(gps("S-mlp", "final", "pybullet"), gps("S-mlp", "median_of_last3", "pybullet"))'
mutant build_p2_arm      'p2 = prediction2(gps("S-mlp", "final", "pybullet"), gps("S-mlp", "best_on_c", "pybullet"))' 'p2 = prediction2(gps("S-gru", "final", "pybullet"), gps("S-gru", "best_on_c", "pybullet"))'
mutant build_p2_final    'p2["final"] = gps("S-mlp", "final", "pybullet")' 'p2["final"] = gps("S-mlp", "best_on_c", "pybullet")'
mutant build_p2_best     'p2["best_on_c"] = gps("S-mlp", "best_on_c", "pybullet")' 'p2["best_on_c"] = gps("S-mlp", "final", "pybullet")'
mutant build_p4_swap     'p4 = prediction4(gps("S-gru", "final", "pybullet"), gps("S-mlp", "final", "pybullet"))' 'p4 = prediction4(gps("S-mlp", "final", "pybullet"), gps("S-gru", "final", "pybullet"))'
mutant build_p4_pick     'p4 = prediction4(gps("S-gru", "final", "pybullet"),' 'p4 = prediction4(gps("S-gru", "best_on_c", "pybullet"),'
mutant build_p5_sim      'final_gp(rows, arm, s, "final", "gpusim"))' 'final_gp(rows, arm, s, "final", "pybullet"))'
mutant build_supported   '"p3_supported": p5["pass"],' '"p3_supported": True,'
mutant build_span        '"span": [FINAL_IDS[0], FINAL_IDS[-1]],' '"span": [FINAL_IDS[0], FINAL_IDS[0]],'
mutant render_word       'return "PASS" if ok else "FAIL"' 'return "FAIL" if ok else "PASS"'
mutant render_p2_count   '({sum(p2['"'"'within'"'"'])} of' '({len(p2['"'"'within'"'"'])} of'
mutant render_raw_arm    'if arm == "P-gpu" else ""' 'if arm == "P-sim" else ""'
mutant render_crossed    "{'crossed' if hit['crossed'] else 'never'}" "{'never' if hit['crossed'] else 'crossed'}"
mutant render_note       'if thr == str(THRESHOLDS[0]) else' 'if thr == str(THRESHOLDS[1]) else'
mutant render_upper      "{block['verdict'].upper()}" "{block['verdict']}"
mutant render_unsupp     '    if not result["p3_supported"]:' '    if result["p3_supported"]:'
mutant render_p5_diff    "{pair['pybullet'] - pair['gpusim']:+.4f}" "{pair['gpusim'] - pair['pybullet']:+.4f}"
mutant main_no_print     'for line in render(result):
            print(line)' 'for line in render(result):
            pass'
mutant main_no_out       '    if a.out:' '    if False:'
mutant main_psim_c       'p.add_argument("--psim-c", default="runs/phase12/c")' 'p.add_argument("--psim-c", default="runs/phase12/train")'
mutant main_psim_train   'p.add_argument("--psim-train", default="runs/phase12/train")' 'p.add_argument("--psim-train", default="runs/phase12/c")'
mutant main_code         '        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0' '        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 1'
# --- follow-up final test (spec 14): spans, constants, tally, F1-F3, table ---
mutant fu_ids_short      'range(1440000, 1440150)' 'range(1440000, 1440149)'
mutant fu_spans_swap     'SPANS = {"final": FINAL_IDS, "followup": FOLLOWUP_IDS}' 'SPANS = {"final": FOLLOWUP_IDS, "followup": FINAL_IDS}'
mutant rows_ignore_lids  'if list(r["lids"]) != list(lids):' 'if list(r["lids"]) != list(FINAL_IDS):'
mutant fu_rows_default   'rows = check_rows(_read(final_path)["rows"], SPANS["followup"])' 'rows = check_rows(_read(final_path)["rows"])'
mutant fu_rows_final     'rows = check_rows(_read(final_path)["rows"], SPANS["followup"])' 'rows = check_rows(_read(final_path)["rows"], SPANS["final"])'
mutant fu_rows_nocheck   'rows = check_rows(_read(final_path)["rows"], SPANS["followup"])' 'rows = _read(final_path)["rows"]'
mutant fu_span_out       'return {"span": [SPANS["followup"][0], SPANS["followup"][-1]],' 'return {"span": [SPANS["final"][0], SPANS["final"][-1]],'
mutant f1_drop_16        'F1_DROP = 15 ' 'F1_DROP = 16 '
mutant f1_drop_14        'F1_DROP = 15 ' 'F1_DROP = 14 '
mutant parked_091        'PARKED_GP = 0.90 ' 'PARKED_GP = 0.91 '
mutant parked_089        'PARKED_GP = 0.90 ' 'PARKED_GP = 0.89 '
mutant bands_44          'CONTROL_BANDS = (45, 225)' 'CONTROL_BANDS = (44, 225)'
mutant bands_46          'CONTROL_BANDS = (45, 225)' 'CONTROL_BANDS = (46, 225)'
mutant bands_224         'CONTROL_BANDS = (45, 225)' 'CONTROL_BANDS = (45, 224)'
mutant bands_226         'CONTROL_BANDS = (45, 225)' 'CONTROL_BANDS = (45, 226)'
mutant three_total_361   '"f2_total": 360,' '"f2_total": 361,'
mutant three_total_359   '"f2_total": 360,' '"f2_total": 359,'
mutant three_seed_101    'THREE = {"seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100,' 'THREE = {"seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 101,'
mutant three_seed_99     'THREE = {"seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100,' 'THREE = {"seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 99,'
mutant three_margin_46   '"f3_margin": 45}' '"f3_margin": 46}'
mutant three_margin_44   '"f3_margin": 45}' '"f3_margin": 44}'
mutant three_need_3      'THREE = {"seeds": (0, 1, 2), "f1_need": 2,' 'THREE = {"seeds": (0, 1, 2), "f1_need": 3,'
mutant three_need_1      'THREE = {"seeds": (0, 1, 2), "f1_need": 2,' 'THREE = {"seeds": (0, 1, 2), "f1_need": 1,'
mutant two_total_241     '"f2_total": 240,' '"f2_total": 241,'
mutant two_total_239     '"f2_total": 240,' '"f2_total": 239,'
mutant two_seed_101      'TWO = {"seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 100,' 'TWO = {"seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 101,'
mutant two_seed_99       'TWO = {"seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 100,' 'TWO = {"seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 99,'
mutant two_margin_31     '"f3_margin": 30}' '"f3_margin": 31}'
mutant two_margin_29     '"f3_margin": 30}' '"f3_margin": 29}'
mutant two_need_1        'TWO = {"seeds": (1, 2), "f1_need": 2,' 'TWO = {"seeds": (1, 2), "f1_need": 1,'
mutant two_seeds_01      'TWO = {"seeds": (1, 2),' 'TWO = {"seeds": (0, 1),'
mutant tally_parked_gt   'counts["parked" if g >= PARKED_GP else "other_timeout"] += 1' 'counts["parked" if g > PARKED_GP else "other_timeout"] += 1'
mutant tally_parked_swap 'counts["parked" if g >= PARKED_GP else "other_timeout"] += 1' 'counts["other_timeout" if g >= PARKED_GP else "parked"] += 1'
mutant tally_no_gps_len  'if len(gps) != len(outcomes) or len(lids) != len(outcomes):' 'if len(lids) != len(outcomes):'
mutant tally_no_lids_len 'if len(gps) != len(outcomes) or len(lids) != len(outcomes):' 'if len(gps) != len(outcomes):'
mutant tally_unknown     '        else:
            raise ValueError(f"row {key} has outcome {o}")' '        else:
            counts["other_timeout"] += 1'
mutant tally_coll_parked '        elif o == "collision":
            counts["collision"] += 1' '        elif o == "collision":
            counts["parked" if g >= PARKED_GP else "collision"] += 1'
mutant tally_gp          '**counts, "gp": float(row["gp"])}' '**counts, "gp": 0.0}'
mutant f1_gt             'ok = [f >= b - F1_DROP for' 'ok = [f > b - F1_DROP for'
mutant f1_plus           'ok = [f >= b - F1_DROP for' 'ok = [f >= b + F1_DROP for'
mutant f1_abs            'ok = [f >= b - F1_DROP for' 'ok = [abs(f - b) <= F1_DROP for'
mutant f1_need_gt        '"pass": sum(ok) >= need}' '"pass": sum(ok) > need}'
mutant f1_any            '"pass": sum(ok) >= need}' '"pass": any(ok)}'
mutant f1_not_strict     'ok = [f >= b - F1_DROP for f, b in zip(finals, bests, strict=True)]' 'ok = [f >= b - F1_DROP for f, b in zip(finals, bests)]'
mutant f2_total_gt       '"pass": total >= total_min and min(finals) >= seed_min}' '"pass": total > total_min and min(finals) >= seed_min}'
mutant f2_seed_gt        '"pass": total >= total_min and min(finals) >= seed_min}' '"pass": total >= total_min and min(finals) > seed_min}'
mutant f2_or             '"pass": total >= total_min and min(finals) >= seed_min}' '"pass": total >= total_min or min(finals) >= seed_min}'
mutant f2_max            '"pass": total >= total_min and min(finals) >= seed_min}' '"pass": total >= total_min and max(finals) >= seed_min}'
mutant f2_no_seed        '"pass": total >= total_min and min(finals) >= seed_min}' '"pass": total >= total_min}'
mutant f3_gt             '"pass": variant >= pgpu - margin}' '"pass": variant > pgpu - margin}'
mutant f3_two_sided      '"pass": variant >= pgpu - margin}' '"pass": abs(variant - pgpu) <= margin}'
mutant f3_diff_sign      'return {"diff": variant - pgpu,' 'return {"diff": pgpu - variant,'
mutant band_lo_lt        'if total <= CONTROL_BANDS[0]:' 'if total < CONTROL_BANDS[0]:'
mutant band_hi_lt        'if total <= CONTROL_BANDS[1]:' 'if total < CONTROL_BANDS[1]:'
mutant wilson_z          '    z = 1.96
' '    z = 1.64
'
mutant wilson_centre     'centre = p + z * z / (2 * n)' 'centre = p'
mutant wilson_denom      'denom = 1 + z * z / n' 'denom = 1'
mutant wilson_wald       'spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))' 'spread = z * math.sqrt(p * (1 - p) / n)'
mutant paired_no_check   'if any(list(r["lids"]) != list(rows[0]["lids"]) for r in rows):' 'if False:'
mutant paired_sign       'd = [successes(variant_rows, j) - successes(pgpu_rows, j) for' 'd = [successes(pgpu_rows, j) - successes(variant_rows, j) for'
mutant paired_pstdev     'half = 1.96 * statistics.stdev(d) * math.sqrt(len(d))' 'half = 1.96 * statistics.pstdev(d) * math.sqrt(len(d))'
mutant paired_no_sqrt    'half = 1.96 * statistics.stdev(d) * math.sqrt(len(d))' 'half = 1.96 * statistics.stdev(d)'
mutant paired_z          'half = 1.96 * statistics.stdev(d) * math.sqrt(len(d))' 'half = 1.64 * statistics.stdev(d) * math.sqrt(len(d))'
mutant paired_lo_hi      'return {"diff": diff, "lo": diff - half, "hi": diff + half}' 'return {"diff": diff, "lo": diff + half, "hi": diff - half}'
mutant verd_sim          '== (arm, seed, pick, "pybullet")]
        if len(hit) != 1:' '== (arm, seed, pick, "gpusim")]
        if len(hit) != 1:'
mutant verd_fin_pick     'fin = [tally(get("S-mlp-nosucc", "final", s))["success"] for s in S]' 'fin = [tally(get("S-mlp-nosucc", "best_on_c", s))["success"] for s in S]'
mutant verd_fin_arm      'fin = [tally(get("S-mlp-nosucc", "final", s))["success"] for s in S]' 'fin = [tally(get("S-mlp", "final", s))["success"] for s in S]'
mutant verd_fin_parked   'fin = [tally(get("S-mlp-nosucc", "final", s))["success"] for s in S]' 'fin = [tally(get("S-mlp-nosucc", "final", s))["success"] + tally(get("S-mlp-nosucc", "final", s))["parked"] for s in S]'
mutant verd_best_pick    'best = [tally(get("S-mlp-nosucc", "best_on_c", s))["success"] for s in S]' 'best = [tally(get("S-mlp-nosucc", "median_of_last3", s))["success"] for s in S]'
mutant verd_pg_arm       'pg = [tally(get("P-gpu", "final", s))["success"] for s in S]' 'pg = [tally(get("P-sim", "final", s))["success"] for s in S]'
mutant verd_f1_need      '"f1": f1(fin, best, rule["f1_need"]),' '"f1": f1(fin, best, 1),'
mutant verd_f1_swap      '"f1": f1(fin, best, rule["f1_need"]),' '"f1": f1(best, fin, rule["f1_need"]),'
mutant verd_f2_best      '"f2": f2(fin, rule["f2_total"], rule["f2_seed"]),' '"f2": f2(best, rule["f2_total"], rule["f2_seed"]),'
mutant verd_f3_best      '"f3": f3(sum(fin), sum(pg), rule["f3_margin"]),' '"f3": f3(sum(best), sum(pg), rule["f3_margin"]),'
mutant verd_f3_margin0   '"f3": f3(sum(fin), sum(pg), rule["f3_margin"]),' '"f3": f3(sum(fin), sum(pg), 0),'
mutant verd_gp_limit     '"f1_gp": [within(a, b, 0.10) for a, b in gp],' '"f1_gp": [within(a, b, 0.0) for a, b in gp],'
mutant fu_finals_sim     'return [r for r in rows if (r["arm"], r["pick"], r["sim"]) == (arm, "final", "pybullet")]' 'return [r for r in rows if (r["arm"], r["pick"]) == (arm, "final")]'
mutant fu_finals_pick    'return [r for r in rows if (r["arm"], r["pick"], r["sim"]) == (arm, "final", "pybullet")]' 'return [r for r in rows if (r["arm"], r["sim"]) == (arm, "pybullet")]'
mutant fu_counting_arm   'counting = sorted({r["seed"] for r in finals("S-mlp-nosucc")})' 'counting = sorted({r["seed"] for r in finals("S-mlp")})'
mutant fu_three_always   'three = verdicts(rows, THREE) if counting == [0, 1, 2] else {"evaluated": False}' 'three = verdicts(rows, THREE) if counting else {"evaluated": False}'
mutant fu_two_two_seeds  'two = verdicts(rows, TWO) if counting == [0, 1, 2] else {"evaluated": False}' 'two = verdicts(rows, TWO) if len(counting) >= 2 else {"evaluated": False}'
mutant fu_two_rule       'two = verdicts(rows, TWO) if' 'two = verdicts(rows, THREE) if'
mutant fu_totals_seedord 't = [tally(r) for r in sorted(finals(arm), key=lambda r: r["seed"])]' 't = [tally(r) for r in sorted(finals(arm), key=lambda r: -r["seed"])]'
mutant fu_totals_n       'k, n = sum(x["success"] for x in t), sum(x["n"] for x in t)' 'k, n = sum(x["success"] for x in t), t[0]["n"]'
mutant fu_totals_parked  'k, n = sum(x["success"] for x in t), sum(x["n"] for x in t)' 'k, n = sum(x["success"] + x["parked"] for x in t), sum(x["n"] for x in t)'
mutant fu_control_arm    'control = {"total": totals["S-mlp"]["success"], "reading": control_reading(totals["S-mlp"]["success"])}' 'control = {"total": totals["S-mlp-nosucc"]["success"], "reading": control_reading(totals["S-mlp-nosucc"]["success"])}'
mutant fu_paired_swap    'paired = paired_diff(finals("S-mlp-nosucc"), finals("P-gpu"))' 'paired = paired_diff(finals("P-gpu"), finals("S-mlp-nosucc"))'
mutant fu_paired_psim    'paired = paired_diff(finals("S-mlp-nosucc"), finals("P-gpu"))' 'paired = paired_diff(finals("S-mlp-nosucc"), finals("P-sim"))'
mutant fu_sent_no_f1     'sentence = bool(three["evaluated"] and three["f1"]["pass"] and three["f2"]["pass"]' 'sentence = bool(three["evaluated"] and three["f2"]["pass"]'
mutant fu_sent_no_f2     'sentence = bool(three["evaluated"] and three["f1"]["pass"] and three["f2"]["pass"]' 'sentence = bool(three["evaluated"] and three["f1"]["pass"]'
mutant fu_sent_no_ctrl   'and control["reading"] == "collapse repeated")' 'and True)'
mutant fu_sent_partly    'and control["reading"] == "collapse repeated")' 'and control["reading"] != "collapse did not repeat")'
mutant fu_dep_all        'and any(three[kk]["pass"] != two[kk]["pass"] for kk in ("f1", "f2", "f3")))' 'and all(three[kk]["pass"] != two[kk]["pass"] for kk in ("f1", "f2", "f3")))'
mutant fu_dep_no_f1      'for kk in ("f1", "f2", "f3")))' 'for kk in ("f2", "f3")))'
mutant fu_dep_no_f2      'for kk in ("f1", "f2", "f3")))' 'for kk in ("f1", "f3")))'
mutant fu_dep_no_f3      'for kk in ("f1", "f2", "f3")))' 'for kk in ("f1", "f2")))'
mutant fu_gap_any_pick   'if (g["pick"], g["sim"]) != ("final", "gpusim"):' 'if g["sim"] != "gpusim":'
mutant fu_gap_no_partner '        if len(pb) != 1:
            continue' '        if len(pb) > 1:
            continue'
mutant fu_gap_limit      '"within": within(float(p["gp"]), float(g["gp"]), 0.05)})' '"within": within(float(p["gp"]), float(g["gp"]), 0.5)})'
mutant fu_gap_succ       '"success_gpusim": tally(g)["success"],' '"success_gpusim": tally(p)["success"],'
mutant fu_curves_any_arm 'if entry["arm"] == "S-mlp-nosucc":' 'if True:'
mutant fu_curves_thr     '**transitions_to(s_curve(Path(runs) / entry["run"]), 0.90)})' '**transitions_to(s_curve(Path(runs) / entry["run"]), 0.95)})'
mutant fu_curves_off     '    if runs and run_list:' '    if False:'
mutant fu_rows_no_tally  '**tally(r)} for r in rows],' '} for r in rows],'
mutant rf_head           'lines = [f"FOLLOWUP span {span[0]}-{span[1]} (PyBullet unless marked)"]' 'lines = [f"FINAL TEST span {span[0]}-{span[1]} (PyBullet unless marked)"]'
mutant rf_control        'lines.append(f"CONTROL S-mlp final: {result[' 'lines.append(f"CONTROL S-mlp-nosucc final: {result['
mutant rf_not_eval       '        if not block["evaluated"]:' '        if block["evaluated"]:'
mutant rf_no_continue    'lines.append(f"{name}: not evaluated (n < 3)")
            continue' 'lines.append(f"{name}: not evaluated (n < 3)")
            break'
mutant rf_names          'for name, block in (("three-seed", result["three"]), ("two-seed", result["two"])):' 'for name, block in (("three-seed", result["two"]), ("two-seed", result["three"])):'
mutant rf_no_gap         '    for g in result["gap"]:' '    for g in []:'
mutant rf_no_curves      '    for c in result["curves"]:' '    for c in []:'
mutant main_span_swap    '    if a.span == "final":' '    if a.span != "final":'
mutant main_fu_no_print  'for line in render_followup(result):
            print(line)' 'for line in render_followup(result):
            pass'
mutant main_final_args   '        if not a.runs or not a.select:' '        if False:'
mutant main_fu_no_runs   'result = build_followup(a.final, a.runs, a.run_list)' 'result = build_followup(a.final)'
restore
echo "restored: $(PT $T | grep -oE '[0-9]+ passed')"
exit $fail
