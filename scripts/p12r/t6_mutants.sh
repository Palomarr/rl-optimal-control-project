# T6 mutant battery (Claude only). Each mutant must turn tests/test_env_sim_state.py red; an EXIT trap restores.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
set +e
D=dreamnav/env.py
cp $D /tmp/t6d.bak; trap "cp /tmp/t6d.bak $D" EXIT
mut() {  # mut <name> <old> <new>: exact single replacement, then run the tests and restore
  $PY - "$D" "$2" "$3" <<'PY' || { echo "$1: NOT APPLIED"; return; }
import sys
f, old, new = sys.argv[1:]
s = open(f).read()
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
PY
  r=$($PY -m pytest -q tests/test_env_sim_state.py 2>&1 | tail -1); echo "$1: $r"; cp /tmp/t6d.bak $D
}
mut a "        self.aviary._updateAndStoreKinematicInformation()
        for k in" "        for k in"
mut b "for k in (\"last_rpy\", \"integral_rpy_e\", \"integral_pos_e\"):" "for k in (\"last_rpy\", \"integral_pos_e\"):"
mut c "            self.yaw_target = float(s[\"yaw_target\"])" "            pass"
cmp $D /tmp/t6d.bak && echo restored
