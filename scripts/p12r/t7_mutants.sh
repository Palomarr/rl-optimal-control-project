# T7 mutant battery (Claude only). Each mutant must turn tests/test_gpusim_geometry.py red; an EXIT trap restores.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
set +e
D=dreamnav/gpusim/geometry.py
cp $D /tmp/t7g.bak; trap "cp /tmp/t7g.bak $D" EXIT
mut() {  # mut <name> <old> <new>: exact single replacement, then run the tests and restore
  $PY - "$D" "$2" "$3" <<'PY' || { echo "$1: NOT APPLIED"; return; }
import sys
f, old, new = sys.argv[1:]
s = open(f).read()
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
PY
  r=$($PY -m pytest -q tests/test_gpusim_geometry.py 2>&1 | tail -1); echo "$1: $r"; cp /tmp/t7g.bak $D
}
mut a "torch.isfinite(tmin), C.LIDAR_START + tmin" "torch.isfinite(tmin), tmin"
mut b "valid = m[:, None, :] & (t_enter" "valid = (m[:, None, :] | True) & (t_enter"
mut c "plane = pos[:, 2] - (C.CYL_HALF_LEN * az.abs()
                         + C.CYL_RADIUS * torch.sqrt(torch.clamp(1.0 - az * az, min=0.0)))" "plane = pos[:, 2] - C.CYL_RADIUS"
mut c2 "        x = _proj_cylinder(y, p, aa)" "        x = p + (y - p) * torch.clamp(C.CYL_RADIUS / torch.clamp(torch.linalg.vector_norm(y - p, dim=-1, keepdim=True), min=1e-30), max=1.0)"
mut d "pm = torch.ones(n, 1, dtype=torch.bool" "pm = torch.zeros(n, 1, dtype=torch.bool"
mut e "CLEARANCE_ITERS: int = 1024" "CLEARANCE_ITERS: int = 2"
cmp $D /tmp/t7g.bak && echo restored
