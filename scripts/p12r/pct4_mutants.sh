#!/usr/bin/env bash
# Phase 12r cloud T4 mutants (Claude). Each mutant must turn the named test red. Run from Git Bash.
REPO="C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
WREPO="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
cd "$REPO" || exit 2
S=scripts/p12r/cloud/pull_cloud.sh
T=tests/test_p12r_cloud_sh.py
KD=$(mktemp -d); cp "$S" "$KD/s.sh"
restore() { cp "$KD/s.sh" "$S"; }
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
  out=$(PT "$T -k pull" | grep -E "^FAILED|^ERROR| passed| failed")
  if echo "$out" | grep -qE "^(FAILED|ERROR).*::$want"; then echo "killed   $name -> $(echo "$out" | grep -cE '^FAILED|^ERROR') red"
  else echo "SURVIVED $name ($out)"; fail=1; fi
}
mutant exclude_dropped      test_pull_local_writes_pulled "$S" \
  'rsync -a --exclude resume.pt.tmp "$REMOTE_OUT/"' 'rsync -a "$REMOTE_OUT/"'
mutant pulled_before_check  test_pull_mismatch_writes_nothing "$S" \
  'if (cd "$LOCAL_OUT" && sha256sum -c --quiet MANIFEST.sha256); then' 'if true; then'
mutant pulled_empty_sum     test_pull_local_writes_pulled "$S" \
  'sum=$(sha256sum "$LOCAL_OUT/MANIFEST.sha256" | cut -d'"' '"' -f1)' 'sum=$(sha256sum < /dev/null | cut -d'"' '"' -f1)'
restore
out=$(PT "$T -k pull" | grep -E "^FAILED|^ERROR| passed| failed"); echo "restored: $out"
echo "$out" | grep -qE "^[0-9]+ passed" || fail=1
git diff --quiet -- "$S" || { echo "pull_cloud.sh not restored"; fail=1; }
[ $fail = 0 ] && echo "ALL MUTANTS KILLED" || echo "MUTANT BATTERY FAILED"
exit $fail
