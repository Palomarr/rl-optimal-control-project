# T5 mutant battery (Claude only). Each mutant must turn tests/test_gpusim_pid.py red; an EXIT trap restores.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
set +e
D=dreamnav/gpusim/pid.py
cp $D /tmp/t5d.bak; trap "cp /tmp/t5d.bak $D" EXIT
mut() {  # mut <name> <old> <new>: exact single replacement, then run the tests and restore
  $PY - "$D" "$2" "$3" <<'PY' || { echo "$1: NOT APPLIED"; return; }
import sys
f, old, new = sys.argv[1:]
s = open(f).read()
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
PY
  r=$($PY -m pytest -q tests/test_gpusim_pid.py 2>&1 | tail -1); echo "$1: $r"; cp /tmp/t5d.bak $D
}
mut a "(cur_rpy - pid.last_rpy) / dt" "(torch.remainder(cur_rpy - pid.last_rpy + math.pi, 2 * math.pi) - math.pi) / dt"
mut b "torch.stack([w, x, y, z], dim=-1)" "torch.stack([x, y, z, w], dim=-1)"
mut c "torch.clamp(integral_rpy_e[..., :2], -1., 1.)" "integral_rpy_e[..., :2]"
mut d "torch.clamp(target_torques, -3200, 3200)" "torch.clamp(target_torques, -3000, 3000)"
mut e "target_euler = scipy_euler_xyz_from_matrix(target_rotation)" "target_euler = scipy_euler_xyz_from_matrix(target_rotation.transpose(-1, -2)).neg()"
cmp $D /tmp/t5d.bak && echo restored
