#!/usr/bin/env bash
# Phase 12r cloud T2 mutants (Claude). Each mutant must turn at least one test red. Run from Git Bash.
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
mutant proc1_returns_btime test_proc1_start_epoch   'return btime + ticks // clk_tck' 'return btime'
mutant pulled_not_skipped  test_manifest_and_pulled '("MANIFEST.sha256", "PULLED", "shutdown.txt"' '("MANIFEST.sha256", "shutdown.txt"'
mutant pulled_any_file     test_manifest_and_pulled 'return pulled.read_text().strip() == _sha256_file(manifest)' 'return True'
mutant a100_name_dropped   test_check_hardware      'if "A100" not in name:' 'if False:'
mutant mem_range_dropped   test_check_hardware      'if not (lo <= mib <= hi):' 'if False:'
mutant compile_dropped     test_build_command       $', wall,\n           "--compile"]' ', wall]'
mutant nosucc_token        test_build_command       'cmd.append("--no-success-term")' 'cmd.append("--no-success")'
mutant exit3_to_0          test_cli_money           'return 0 if wall_ok(limit) else 3' 'return 0'
restore
out=$(PT "$T" | grep -E "^FAILED|^ERROR| passed| failed"); echo "restored: $out"
echo "$out" | grep -qE "^[0-9]+ passed" || fail=1
[ $fail = 0 ] && echo "ALL MUTANTS KILLED" || echo "MUTANT BATTERY FAILED"
exit $fail
