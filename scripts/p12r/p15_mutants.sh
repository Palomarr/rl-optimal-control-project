#!/usr/bin/env bash
# Phase 12r spec 15 (nosucc replication) mutants (Claude). Each mutant must turn at least one test red.
# Run from Git Bash. The mutants are applied to a copy of scripts/ and tests/ outside the repo (the working
# tree is never changed); dreamnav is imported from the repo. The first run is the unmutated copy (known good).
REPO="C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
WREPO="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
KD=$(mktemp -d)
trap 'rm -rf "$KD"' EXIT
cp -r "$REPO/scripts" "$REPO/tests" "$REPO/pyproject.toml" "$KD/" || exit 2
mkdir "$KD/data" && cp "$REPO/data/planned-ranges.json" "$KD/data/" || exit 2   # read by test_constants
find "$KD" -name __pycache__ -type d -prune -exec rm -rf {} +
cd "$KD" || exit 2
WKD=$(MSYS_NO_PATHCONV=1 wsl -e wslpath -a "$(pwd -W)")
FF=scripts/p12r/final_fly.py;        TFF=tests/test_sm_replication_fly.py
FP=scripts/p12r/final_part2.py;      TFP=tests/test_sm_replication.py
CL=scripts/p12r/cloud/cloud_lib.py;  TCL=tests/test_p12r_cloud_sh.py
for f in "$FF" "$FP" "$CL"; do cp "$f" "$f.orig"; done
PT() {
  MSYS_NO_PATHCONV=1 wsl -e bash -lc "cd '$WKD' && PYTHONPATH='$WREPO' /home/palomar/venvs/dreamnav/bin/python -m pytest -q -p no:cacheprovider $*" 2>&1
}
fail=0
good=$(PT "$TFF" "$TFP" "$TCL" | tail -1)
echo "known good: $good"
echo "$good" | grep -qE "^[0-9]+ passed" || { echo "the unmutated copy is not green"; exit 2; }
apply() {  # file old new [old new ...]: fixed strings, each must occur exactly once; \n in a pattern is the file's newline
  python - "$@" <<'PY'
import sys
p, pairs = sys.argv[1], sys.argv[2:]
s = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
for old, new in zip(pairs[::2], pairs[1::2]):
    old, new = old.replace("\n", nl), new.replace("\n", nl)
    assert old != new, old
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="").write(s)
PY
}
mutant() {  # name, file, test, old, new [old new ...]
  local name=$1 file=$2 test=$3; shift 3
  cp "$file.orig" "$file"
  if ! apply "$file" "$@"; then echo "MUTANT $name: pattern not found exactly once"; fail=1; cp "$file.orig" "$file"; return; fi
  out=$(PT -x "$test" | grep -E "^FAILED|^ERROR| passed| failed| error")
  if echo "$out" | grep -qE "^FAILED|^ERROR| failed| error"; then echo "killed   $name"
  else echo "SURVIVED $name"; fail=1; fi
  cp "$file.orig" "$file"
}
sub() {  # name, file, test, line, a, b: the mutant is line with a replaced by b
  mutant "$1" "$2" "$3" "$4" "${4/"$5"/"$6"}"
}

# --- final_fly.py: the span, the list spans, the per-arm rules
mutant ff_ids_followup   $FF $TFF 'REPLICATION_IDS = tuple(range(1450000, 1450150))' 'REPLICATION_IDS = tuple(range(1440000, 1440150))'
mutant ff_ids_shifted    $FF $TFF 'REPLICATION_IDS = tuple(range(1450000, 1450150))' 'REPLICATION_IDS = tuple(range(1450001, 1450151))'
mutant ff_list_spans     $FF $TFF 'LIST_SPANS = ("followup", "replication")' 'LIST_SPANS = ("followup",)'
A1='"S-gru-nosucc": {"run": "rent-gru-s{seed}-nosucc", "kind": "s", "root": "runs", "select": True,'
A2='"S-mlp-nosucc-clu": {"run": "clu-mlp-s{seed}-nosucc", "kind": "s", "root": "runs", "select": True,'
A3='"S-mlp-nosucc": {"run": "rent-mlp-s{seed}-nosucc", "kind": "s", "root": "runs", "select": False,'
A4='"S-mlp": {"run": "mlp-s{seed}", "kind": "s", "root": "runs", "select": False, "cfg": ("mlp", False)},'
A5='"S-gru": {"run": "gru-s{seed}", "kind": "s", "root": "runs", "select": False, "cfg": ("gru", False)},'
A6='"P-gpu": {"run": "ppo-s{seed}", "kind": "ppo", "root": "runs", "select": False, "cfg": None},'
A7='"P-sim": {"run": "psim-s{seed}", "kind": "ppo", "root": "psim", "select": False, "cfg": None},'
C1=$'"select": True,\n                     "cfg": ("gru", True)},'
C2=$'"select": True,\n                         "cfg": ("mlp", True)},'
C3=$'"select": False,\n                     "cfg": ("mlp", True)},'
sub rule_gru_run     $FF $TFF "$A1" 'rent-gru-s{seed}-nosucc' 'rent-mlp-s{seed}-nosucc'
sub rule_gru_kind    $FF $TFF "$A1" '"kind": "s"' '"kind": "ppo"'
sub rule_gru_root    $FF $TFF "$A1" '"root": "runs"' '"root": "psim"'
sub rule_gru_select  $FF $TFF "$A1" '"select": True' '"select": False'
sub rule_gru_cfg_arm $FF $TFF "$C1" '("gru", True)' '("mlp", True)'
sub rule_gru_cfg_var $FF $TFF "$C1" '("gru", True)' '("gru", False)'
sub rule_clu_run     $FF $TFF "$A2" 'clu-mlp-s{seed}-nosucc' 'rent-mlp-s{seed}-nosucc'
sub rule_clu_kind    $FF $TFF "$A2" '"kind": "s"' '"kind": "ppo"'
sub rule_clu_root    $FF $TFF "$A2" '"root": "runs"' '"root": "psim"'
sub rule_clu_select  $FF $TFF "$A2" '"select": True' '"select": False'
sub rule_clu_cfg_arm $FF $TFF "$C2" '("mlp", True)' '("gru", True)'
sub rule_clu_cfg_var $FF $TFF "$C2" '("mlp", True)' '("mlp", False)'
sub rule_rent_run    $FF $TFF "$A3" 'rent-mlp-s{seed}-nosucc' 'clu-mlp-s{seed}-nosucc'
sub rule_rent_kind   $FF $TFF "$A3" '"kind": "s"' '"kind": "ppo"'
sub rule_rent_root   $FF $TFF "$A3" '"root": "runs"' '"root": "psim"'
sub rule_rent_select $FF $TFF "$A3" '"select": False' '"select": True'
sub rule_rent_cfg_arm $FF $TFF "$C3" '("mlp", True)' '("gru", True)'
sub rule_rent_cfg_var $FF $TFF "$C3" '("mlp", True)' '("mlp", False)'
sub rule_smlp_run    $FF $TFF "$A4" '"mlp-s{seed}"' '"gru-s{seed}"'
sub rule_smlp_kind   $FF $TFF "$A4" '"kind": "s"' '"kind": "ppo"'
sub rule_smlp_root   $FF $TFF "$A4" '"root": "runs"' '"root": "psim"'
sub rule_smlp_select $FF $TFF "$A4" '"select": False' '"select": True'
sub rule_smlp_cfg_arm $FF $TFF "$A4" '("mlp", False)' '("gru", False)'
sub rule_smlp_cfg_var $FF $TFF "$A4" '("mlp", False)' '("mlp", True)'
sub rule_sgru_run    $FF $TFF "$A5" '"gru-s{seed}"' '"mlp-s{seed}"'
sub rule_sgru_kind   $FF $TFF "$A5" '"kind": "s"' '"kind": "ppo"'
sub rule_sgru_root   $FF $TFF "$A5" '"root": "runs"' '"root": "psim"'
sub rule_sgru_select $FF $TFF "$A5" '"select": False' '"select": True'
sub rule_sgru_cfg_arm $FF $TFF "$A5" '("gru", False)' '("mlp", False)'
sub rule_sgru_cfg_var $FF $TFF "$A5" '("gru", False)' '("gru", True)'
sub rule_pgpu_run    $FF $TFF "$A6" '"ppo-s{seed}"' '"psim-s{seed}"'
sub rule_pgpu_kind   $FF $TFF "$A6" '"kind": "ppo"' '"kind": "s"'
sub rule_pgpu_root   $FF $TFF "$A6" '"root": "runs"' '"root": "psim"'
sub rule_pgpu_select $FF $TFF "$A6" '"select": False' '"select": True'
sub rule_pgpu_cfg    $FF $TFF "$A6" '"cfg": None' '"cfg": ("mlp", False)'
sub rule_psim_run    $FF $TFF "$A7" '"psim-s{seed}"' '"ppo-s{seed}"'
sub rule_psim_kind   $FF $TFF "$A7" '"kind": "ppo"' '"kind": "s"'
sub rule_psim_root   $FF $TFF "$A7" '"root": "psim"' '"root": "runs"'
sub rule_psim_select $FF $TFF "$A7" '"select": False' '"select": True'
sub rule_psim_cfg    $FF $TFF "$A7" '"cfg": None' '"cfg": ("mlp", False)'
# --- final_fly.py: the checks
RULE='if e["run"] != want or e["kind"] != rule["kind"] or e["root"] != rule["root"]:'
mutant rule_check_removed $FF $TFF "$RULE" 'if False:'
sub rule_check_no_run    $FF $TFF "$RULE" 'e["run"] != want or ' ''
sub rule_check_no_kind   $FF $TFF "$RULE" ' or e["kind"] != rule["kind"]' ''
sub rule_check_no_root   $FF $TFF "$RULE" ' or e["root"] != rule["root"]' ''
mutant rules_not_passed  $FF $TFF 'rules=REPLICATION_RULES if a.span == "replication" else None' 'rules=None'
mutant cfg_not_called    $FF $TFF '        return check_cfg(check_files(out), rules)' '        return check_files(out)'
mutant cfg_no_compare    $FF $TFF 'if got != want or cfg["seed"] != t["seed"]:' 'if False:'
mutant cfg_ignores_seed  $FF $TFF 'if got != want or cfg["seed"] != t["seed"]:' 'if got != want:'
mutant cfg_ignores_var   $FF $TFF 'got = (cfg["arm"], bool(cfg.get("no_success_term", False)))' 'got = (cfg["arm"], want[1])'
mutant cfg_ignores_arm   $FF $TFF 'got = (cfg["arm"], bool(cfg.get("no_success_term", False)))' 'got = (want[0], bool(cfg.get("no_success_term", False)))'
mutant merge_first_silent $FF $TFF 'if seen[key] != r["label"]:' 'if False:'
mutant merge_last_silent $FF $TFF '            if key in seen:' '            if False:'
mutant stamp_no_refusal  $FF $TFF 'raise ValueError("the file holds rows without a stamp")' 'pass'
mutant stamp_other_commit $FF $TFF 'if sim in meta and meta[sim] != stamp:' 'if False:'
mutant stamp_other_span  $FF $TFF 'if meta["span"] != span:' 'if False:'

# --- final_part2.py: the span, thresholds and bands
mutant fp_ids_followup   $FP $TFP 'REPLICATION_IDS = tuple(range(1450000, 1450150))' 'REPLICATION_IDS = tuple(range(1440000, 1440150))'
mutant fp_ids_shifted    $FP $TFP 'REPLICATION_IDS = tuple(range(1450000, 1450150))' 'REPLICATION_IDS = tuple(range(1450001, 1450151))'
G='G = {"arm": "S-gru-nosucc", "seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100, "f3_margin": 45}'
M='M = {"arm": "S-mlp-nosucc-clu", "seeds": (1, 2), "f1_need": 2, "f2_total": 240, "f2_seed": 100, "f3_margin": 30}'
R='R = {"arm": "S-mlp-nosucc", "seeds": (0, 1, 2), "f1_need": 2, "f2_total": 360, "f2_seed": 100, "f3_margin": 45}'
for spec in "G:$G:360:45" "M:$M:240:30" "R:$R:360:45"; do
  n=${spec%%:*}; rest=${spec#*:}; margin=${rest##*:}; rest=${rest%:*}; total=${rest##*:}; line=${rest%:*}
  [ "$n" != R ] && sub ${n}_f1_need_1 $FP $TFP "$line" '"f1_need": 2' '"f1_need": 1'   # R has no F1 criterion (R1 = F2, R2 = F3)
  [ "$n" != R ] && sub ${n}_f1_need_3 $FP $TFP "$line" '"f1_need": 2' '"f1_need": 3'
  sub ${n}_total_minus  $FP $TFP "$line" "\"f2_total\": $total" "\"f2_total\": $((total - 1))"
  sub ${n}_total_plus   $FP $TFP "$line" "\"f2_total\": $total" "\"f2_total\": $((total + 1))"
  sub ${n}_seed_minus   $FP $TFP "$line" '"f2_seed": 100' '"f2_seed": 99'
  sub ${n}_seed_plus    $FP $TFP "$line" '"f2_seed": 100' '"f2_seed": 101'
  sub ${n}_margin_minus $FP $TFP "$line" "\"f3_margin\": $margin" "\"f3_margin\": $((margin - 1))"
  sub ${n}_margin_plus  $FP $TFP "$line" "\"f3_margin\": $margin" "\"f3_margin\": $((margin + 1))"
done
sub G_seeds          $FP $TFP "$G" '"seeds": (0, 1, 2)' '"seeds": (1, 2)'
sub M_seeds          $FP $TFP "$M" '"seeds": (1, 2)' '"seeds": (0, 1, 2)'
sub M_arm            $FP $TFP "$M" '"S-mlp-nosucc-clu"' '"S-mlp-nosucc"'
mutant m4_14             $FP $TFP 'M4_DIFF = 15 ' 'M4_DIFF = 14 '
mutant m4_16             $FP $TFP 'M4_DIFF = 15 ' 'M4_DIFF = 16 '
mutant m4_signed         $FP $TFP 'all(abs(d) <= M4_DIFF for d in diffs)' 'all(d <= M4_DIFF for d in diffs)'
mutant pair_29           $FP $TFP 'PAIR_BANDS = (30, 150)' 'PAIR_BANDS = (29, 150)'
mutant pair_31           $FP $TFP 'PAIR_BANDS = (30, 150)' 'PAIR_BANDS = (31, 150)'
mutant pair_149          $FP $TFP 'PAIR_BANDS = (30, 150)' 'PAIR_BANDS = (30, 149)'
mutant pair_151          $FP $TFP 'PAIR_BANDS = (30, 150)' 'PAIR_BANDS = (30, 151)'
mutant median_minus      $FP $TFP 'PGPU_MEDIAN_090 = 2_461_696' 'PGPU_MEDIAN_090 = 2_461_695'
mutant median_plus       $FP $TFP 'PGPU_MEDIAN_090 = 2_461_696' 'PGPU_MEDIAN_090 = 2_461_697'
mutant w1_le             $FP $TFP 'h["transitions"] < PGPU_MEDIAN_090' 'h["transitions"] <= PGPU_MEDIAN_090'
mutant w1_any            $FP $TFP '    return {"ok": ok, "pass": all(ok)}' '    return {"ok": ok, "pass": any(ok)}'
# --- final_part2.py: states, verdicts, sentences, refusals
mutant stopped_is_skip   $FP $TFP 'WHY_FAIL = ("stopped", "late")' 'WHY_FAIL = ("late",)' 'WHY_SKIP = ("node", "provider", "queue", "budget")' 'WHY_SKIP = ("stopped", "node", "provider", "queue", "budget")'
mutant late_is_skip      $FP $TFP 'WHY_FAIL = ("stopped", "late")' 'WHY_FAIL = ("stopped",)' 'WHY_SKIP = ("node", "provider", "queue", "budget")' 'WHY_SKIP = ("late", "node", "provider", "queue", "budget")'
mutant node_is_fail      $FP $TFP 'WHY_FAIL = ("stopped", "late")' 'WHY_FAIL = ("stopped", "late", "node")' 'WHY_SKIP = ("node", "provider", "queue", "budget")' 'WHY_SKIP = ("provider", "queue", "budget")'
mutant m3_three_seeds    $FP $TFP 'pg = [tally(get("P-gpu", "final", s))["success"] for s in S]' 'pg = [tally(get("P-gpu", "final", s))["success"] for s in SEEDS]'
mutant gru_no_control    $FP $TFP $'g["f2"]["pass"]\n                        and controls["S-gru"]["reading"] == "collapse repeated")' 'g["f2"]["pass"])'
mutant gru_no_f1         $FP $TFP 'g_state == "evaluated" and g["f1"]["pass"] and g["f2"]["pass"]' 'g_state == "evaluated" and g["f2"]["pass"]'
mutant gru_no_f2         $FP $TFP 'g_state == "evaluated" and g["f1"]["pass"] and g["f2"]["pass"]' 'g_state == "evaluated" and g["f1"]["pass"]'
mutant clu_no_control    $FP $TFP $'m["f2"]["pass"]\n                            and pair["reading"] == "collapse repeated")' 'm["f2"]["pass"])'
mutant clu_no_f1         $FP $TFP 'm_state == "evaluated" and m["f1"]["pass"] and m["f2"]["pass"]' 'm_state == "evaluated" and m["f2"]["pass"]'
mutant clu_no_f2         $FP $TFP 'm_state == "evaluated" and m["f1"]["pass"] and m["f2"]["pass"]' 'm_state == "evaluated" and m["f1"]["pass"]'
mutant clu_wrong_control $FP $TFP 'and pair["reading"] == "collapse repeated")' 'and controls["S-mlp"]["reading"] == "collapse repeated")'
mutant pair_all_seeds    $FP $TFP 'pair_total = sum(succ("S-mlp", s) for s in (1, 2))' 'pair_total = sum(succ("S-mlp", s) for s in (0, 1, 2))'
mutant budget_for_gru    $FP $TFP 'if a["why"] == "budget" and a["arm"] != M["arm"]:' 'if False:'
mutant absent_any_arm    $FP $TFP 'if a["arm"] not in (G["arm"], M["arm"]):' 'if False:'
mutant no_final_row_check $FP $TFP 'if (e["arm"], e["seed"]) not in have:' 'if False:'
mutant span_not_checked  $FP $TFP 'if span != "replication":' 'if False:'
mutant cost_scores_unscored $FP $TFP 'if not snaps or not all((d / "score.json").is_file() for d in snaps):' 'if not snaps:'
mutant cost_any_scored   $FP $TFP 'not all((d / "score.json").is_file() for d in snaps)' 'not any((d / "score.json").is_file() for d in snaps)'
mutant w1_budget_ignored $FP $TFP 'elif any(c["0.9"] == "not scored" for c in cluster):' 'elif False:'
mutant w1_reads_rented   $FP $TFP 'hits = [transitions_to(s_curve(Path(runs) / e["run"]), 0.90) for e in entries if e["arm"] == M["arm"]]' 'hits = [transitions_to(s_curve(Path(runs) / e["run"]), 0.90) for e in entries if e["arm"] in (G["arm"], M["arm"])]'
# --- final_part2.py: the printed table and main
mutant g_fail_two_lines  $FP $TFP 'fail_or_skip(g["state"], "G1-G3", "G", 3, 3)' 'fail_or_skip(g["state"], "G1-G3", "G", 2, 3)'
mutant m_fail_three_lines $FP $TFP 'fail_or_skip(m["state"], "M1-M4, W1", "M", 4, 2)' 'fail_or_skip(m["state"], "M1-M4, W1", "M", 3, 2)'
mutant w1_fail_line_dropped $FP $TFP 'lines.append("W1: FAIL (a run was stopped or late, spec 15.16 item 1)")' 'pass'
mutant w1_budget_line_dropped $FP $TFP 'lines.append("W1: not evaluated (budget)")' 'pass'
mutant w1_line_when_skipped $FP $TFP '    if m["state"] != "not evaluated":' '    if m["state"] != "fail":'
mutant main_no_run_list  $FP $TFP '        if not a.run_list:' '        if False:'

# --- the cloud launcher (Task 4)
mutant cloud_arm_mlp     $CL $TCL '"--arm", arm, "--seed"' '"--arm", "mlp", "--seed"'

echo "restored: $(PT "$TFF" "$TFP" "$TCL" | tail -1)"
exit $fail
