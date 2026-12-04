# T3 mutant battery (Claude only). Each mutant must turn tests/test_gpusim_dynamics.py red; an EXIT trap restores.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
set +e
D=dreamnav/gpusim/dynamics.py
cp $D /tmp/t3d.bak; trap "cp /tmp/t3d.bak $D" EXIT
mut() {  # mut <name> <old> <new>: exact single replacement, then run the tests and restore
  $PY - "$D" "$2" "$3" <<'PY' || { echo "$1: NOT APPLIED"; return; }
import sys
f, old, new = sys.argv[1:]
s = open(f).read()
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
PY
  r=$($PY -m pytest -q tests/test_gpusim_dynamics.py 2>&1 | tail -1); echo "$1: $r"; cp /tmp/t3d.bak $D
}
mut a "(k1 + k2 * x.norm(dim=-1, keepdim=True))" "(k1 + 0 * x.norm(dim=-1, keepdim=True))"
mut b "gyro_term = torch.cross(w_b, J * w_b, dim=-1)" "gyro_term = torch.zeros_like(w_b)"
mut c "tz = (torch.tensor(C.YAW_TORQUE_SIGN" "tz = (-torch.tensor(C.YAW_TORQUE_SIGN"
mut d "rpm = rpm.clamp(0, C.MAX_RPM)" "rpm = rpm"
cmp $D /tmp/t3d.bak && echo restored
