#!/usr/bin/env bash
# Phase 12r cloud T1 mutants (Claude). Each mutant must turn at least one test red. Run from Git Bash.
REPO="C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
WREPO="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
cd "$REPO" || exit 2
M=scripts/p12r/cloud/cloud_lib.py
T=tests/test_p12r_cloud.py
KD=$(mktemp -d); cp "$M" "$KD/m.py"
restore() { cp "$KD/m.py" "$M"; }
trap 'restore; rm -rf "$KD"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '$WREPO/scripts/p12r/pytest.sh' $*" 2>&1; }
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
mutant() {  # name, expected red test, old, new [old new ...]
  local name=$1 want=$2; shift 2
  restore
  apply "$M" "$@" || { echo "MUTANT $name: pattern not found exactly once"; fail=1; return; }
  out=$(PT "$T" | grep -E "^FAILED|^ERROR| passed| failed")
  if echo "$out" | grep -qE "^(FAILED|ERROR).*::$want"; then echo "killed   $name -> $(echo "$out" | grep -cE '^FAILED|^ERROR') red"
  else echo "SURVIVED $name ($out)"; fail=1; fi
}
mutant ledger_last_value   test_ledger_sums_highest_per_start 'if start not in best or seconds > best[start]:' 'if True:'
mutant margin_dropped      test_wall_limit_margin_and_floor   '* 3600) - MARGIN_S' '* 3600)'
mutant wall_ok_strict      test_wall_limit_margin_and_floor   'limit_s >= MIN_WALL_S' 'limit_s > MIN_WALL_S'
mutant exit0_after_restart test_next_action_table \
  $'    if exit_code == 0:\n        return "cap_stop"\n    if it_now > it_start and restarts < MAX_RESTARTS:\n        return "restart"\n' \
  $'    if it_now > it_start and restarts < MAX_RESTARTS:\n        return "restart"\n    if exit_code == 0:\n        return "cap_stop"\n'
mutant restarts_le         test_next_action_table             'restarts < MAX_RESTARTS' 'restarts <= MAX_RESTARTS'
mutant warmup_dropped      test_speed_skips_warmup_and_gaps   'it_done >= first[start_no] + WARMUP_ITERS and ' ''
mutant same_start_dropped  test_speed_skips_warmup_and_gaps   '        if s1 == s2:' '        if True:'
mutant next_n_dropped      test_projected_cost                '((n - it_done) + next_n)' '((n - it_done))'
restore
out=$(PT "$T" | grep -E "^FAILED|^ERROR| passed| failed"); echo "restored: $out"
echo "$out" | grep -qE "^[0-9]+ passed" || fail=1
[ $fail = 0 ] && echo "ALL MUTANTS KILLED" || echo "MUTANT BATTERY FAILED"
exit $fail
