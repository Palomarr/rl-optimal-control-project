#!/usr/bin/env bash
# Phase 12r Part 2 T17 final_part2 mutants (Claude). Each mutant must turn at least one test red. Run from Git Bash.
# MUT_ROOT=<dir holding scripts/p12r/final_part2.py and tests/test_sm_final_part2.py> runs it on a copy outside the repo.
REPO="C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
cd "${MUT_ROOT:-$REPO}" || exit 2
M=scripts/p12r/final_part2.py
T=tests/test_sm_final_part2.py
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
mutant p2_not_strict     'zip(finals, bests, strict=True)]' 'zip(finals, bests)]'
mutant p4_mean           'mg, mm = statistics.median(gru), statistics.median(mlp)' 'mg, mm = statistics.mean(gru), statistics.mean(mlp)'
mutant p4_sign           '"diff": mg - mm,' '"diff": mm - mg,'
mutant p4_limit_low      '"pass": within(mg, mm, 0.10)}' '"pass": within(mg, mm, 0.05)}'
mutant p4_limit_high     '"pass": within(mg, mm, 0.10)}' '"pass": within(mg, mm, 0.20)}'
mutant p5_limit_high     'if not within(pb, gs, 0.05)]' 'if not within(pb, gs, 0.10)]'
mutant p5_limit_low      'if not within(pb, gs, 0.05)]' 'if not within(pb, gs, 0.04)]'
mutant p5_pass_true      '"pass": not failures}' '"pass": True}'
mutant rows_no_span      'if list(r["lids"]) != list(FINAL_IDS):' 'if False:'
mutant rows_len_only     'if list(r["lids"]) != list(FINAL_IDS):' 'if len(r["lids"]) != len(FINAL_IDS):'
mutant rows_no_dup       'if key in seen:' 'if False:'
mutant rows_key3         'key = (r["arm"], r["seed"], r["pick"], r["sim"])' 'key = (r["arm"], r["seed"], r["pick"])'
mutant final_gp_many     '    if len(hit) != 1:' '    if len(hit) < 1:'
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
mutant main_no_print     '        print(line)' '        pass'
mutant main_no_out       '    if a.out:' '    if False:'
mutant main_psim_c       'p.add_argument("--psim-c", default="runs/phase12/c")' 'p.add_argument("--psim-c", default="runs/phase12/train")'
mutant main_psim_train   'p.add_argument("--psim-train", default="runs/phase12/train")' 'p.add_argument("--psim-train", default="runs/phase12/c")'
mutant main_code         '        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0' '        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 1'
restore
echo "restored: $(PT $T | grep -oE '[0-9]+ passed')"
exit $fail
