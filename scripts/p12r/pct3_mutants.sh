#!/usr/bin/env bash
# Phase 12r cloud T3 mutants (Claude). Each mutant must turn the named test red. Run from Git Bash.
REPO="C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
WREPO="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
cd "$REPO" || exit 2
S=scripts/p12r/cloud/train_cloud.sh
L=scripts/p12r/cloud/cloud_lib.py
T=tests/test_p12r_cloud_sh.py
KD=$(mktemp -d); cp "$S" "$KD/s.sh"; cp "$L" "$KD/l.py"
restore() { cp "$KD/s.sh" "$S"; cp "$KD/l.py" "$L"; }
trap 'restore; rm -rf "$KD"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '$WREPO/scripts/p12r/pytest.sh' $*" 2>&1; }
fail=0
apply() {  # file old new [old new ...]: fixed strings, each must occur exactly once when applied
  MSYS_NO_PATHCONV=1 python - "$@" <<'PY'
import sys
p, pairs = sys.argv[1], sys.argv[2:]
s = open(p, encoding="utf-8", newline="").read()
for old, new in zip(pairs[::2], pairs[1::2]):
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="").write(s)
PY
}
mutant() {  # name, expected red test, file, old, new [old new ...]
  local name=$1 want=$2 file=$3; shift 3
  restore
  apply "$file" "$@" || { echo "MUTANT $name: pattern not found exactly once"; fail=1; return; }
  out=$(PT "$T" | grep -E "^FAILED|^ERROR| passed| failed")
  if echo "$out" | grep -qE "^(FAILED|ERROR).*::$want"; then echo "killed   $name -> $(echo "$out" | grep -cE '^FAILED|^ERROR') red"
  else echo "SURVIVED $name ($out)"; fail=1; fi
}
mutant cap_stop_restarts    test_loop_exit_zero_is_cap_stop "$S" \
  '[ "$ACTION" = restart ] || break' '[ "$ACTION" = restart ] || [ "$ACTION" = cap_stop ] || break'
mutant rm_pulled_dropped    test_loop_stale_pulled_does_not_power_off "$S" $'rm -f "$OUT/PULLED"\n' ''
mutant pulled_any_file      test_loop_stale_pulled_does_not_power_off "$S" \
  'while ! lib pulled-ok "$OUT"; do' 'while ! [ -f "$OUT/PULLED" ]; do'
mutant next_on_any_action   test_next_run_starts_only_after_done "$S" \
  'if [ "$ACTION" = done ] && [ -n "$NEXT" ]; then' 'if [ -n "$NEXT" ]; then'
mutant wall_exit3_ignored   test_wall_limit_refusal_starts_nothing "$S" \
  'if [ $? -ne 0 ]; then ACTION=cap_stop; break; fi' 'if false; then ACTION=cap_stop; break; fi'
mutant capkill_ignored      test_cap_pending_sigterm_after_save "$S" \
  'if [ "$CAPKILL" -eq 1 ] && [ "$ACTION" != done ]; then ACTION=cap_stop; fi' ':'
mutant sigterm_without_save test_cap_pending_sigterm_after_save "$S" \
  ' && [ "$OUT/resume.pt" -nt "$OUT/.cap-pending" ]; then' '; then'
mutant manifest_too_early   test_loop_crash_then_finish "$S" \
  'RESTARTS=0; CAPKILL=0; ACTION=; RC=0; IT_NOW=0' 'RESTARTS=0; CAPKILL=0; ACTION=; RC=0; IT_NOW=0; lib manifest "$OUT"' \
  $'rm -f "$OUT/.cap-pending"\nlib manifest "$OUT"\n' $'rm -f "$OUT/.cap-pending"\n'
mutant resume_dropped       test_command_equals_train_sbatch "$L" '"--resume", ' ''
restore
out=$(PT "$T" | grep -E "^FAILED|^ERROR| passed| failed"); echo "restored: $out"
echo "$out" | grep -qE "^[0-9]+ passed" || fail=1
git diff --quiet -- "$L" || { echo "cloud_lib.py not restored"; fail=1; }
[ $fail = 0 ] && echo "ALL MUTANTS KILLED" || echo "MUTANT BATTERY FAILED"
exit $fail
