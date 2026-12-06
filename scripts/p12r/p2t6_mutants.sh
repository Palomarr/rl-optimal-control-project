#!/usr/bin/env bash
# Phase 12r Part 2 T6 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# geometry.py is restored from a copy kept outside the repo (never git checkout over the working file).
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
G=dreamnav/gpusim/geometry.py
KG=$(mktemp); cp "$G" "$KG"
trap 'cp "$KG" "$G"; rm -f "$KG"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' tests/test_gpusim_soft_clearance.py" 2>&1; }
fail=0
mutant() {  # name, expected red test, old (fixed string), new
  cp "$KG" "$G"
  python - "$G" "$3" "$4" <<'PY' || { echo "MUTANT $1: pattern not found exactly once"; fail=1; return; }
import sys
p, old, new = sys.argv[1:4]; s = open(p, encoding="utf-8", newline="").read()
assert s.count(old) == 1, s.count(old)
open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new))
PY
  out=$(PT)
  if echo "$out" | grep -q "FAILED tests/test_gpusim_soft_clearance.py::$2"; then echo "killed   $1 -> $2 ($(echo "$out" | grep -oE '[0-9]+ failed'))"
  else echo "SURVIVED $1 (expected $2 red)"; fail=1; fi
}
AWAY=test_soft_clearance_grad_points_away_from_box
mutant detach_p_cyl      $AWAY '    p_cyl = p + torch.einsum("nij,nbj->nbi", R, body)' '    p_cyl = (p + torch.einsum("nij,nbj->nbi", R, body)).detach()'
mutant sign_flip         $AWAY 'dist = dist0 + (_safe_norm(p_cyl - y) - _safe_norm(p_cyl - y).detach())' 'dist = dist0 - (_safe_norm(p_cyl - y) - _safe_norm(p_cyl - y).detach())'
mutant plane_unsafe_norm test_soft_clearance_plane_grad_fp32_near_level '    plane = plane_ref.detach() + (plane_soft - plane_soft.detach())' '    plane = plane_ref'
mutant clearance_edited  test_clearance_golden_unchanged '    """Signed distance between the drone' '    """Signed  distance between the drone'
mutant lidar_edited      test_clearance_golden_unchanged '    t1 = (cc - hh - oo) / dd' '    t1 = (cc - hh - oo) / (dd + 0.0)'
mutant lidar_raw_divisor test_lidar_grad_finite_at_identity '    safe = torch.where(zero, torch.ones_like(dd), dd)' '    safe = dd'
mutant lidar_no_result_guard test_lidar_ranges_grad_matches_lidar_ranges '    t1 = torch.where(zero, torch.where(n1 > 0, inf, -inf), n1 / safe)' '    t1 = n1 / safe'
mutant lidar_inf_sign    test_lidar_ranges_grad_matches_lidar_ranges 'torch.where(n2 < 0, -inf, inf)' 'torch.where(n2 < 0, inf, -inf)'
mutant lidar_detached    test_lidar_ranges_grad_matches_finite_differences '    o = pos[:, None, :] + d * C.LIDAR_START  # [N,32,3]
    c, h, m = _with_plane(box_c, box_h, box_mask)  # [N,B+1,3], [N,B+1,3], [N,B+1]
    oo = o[:, :, None, :]  # [N,32,1,3]
    dd = d[:, :, None, :]
    cc = c[:, None, :, :]  # [N,1,B+1,3]
    hh = h[:, None, :, :]
    n1' '    o = (pos[:, None, :] + d * C.LIDAR_START).detach()  # [N,32,3]
    c, h, m = _with_plane(box_c, box_h, box_mask)  # [N,B+1,3], [N,B+1,3], [N,B+1]
    oo = o[:, :, None, :]  # [N,32,1,3]
    dd = d[:, :, None, :]
    cc = c[:, None, :, :]  # [N,1,B+1,3]
    hh = h[:, None, :, :]
    n1'
cp "$KG" "$G"
echo "fail=$fail"; exit $fail
