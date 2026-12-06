#!/usr/bin/env bash
# Phase 12r Part 2 T2 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# The module is restored from a copy kept outside the repo (never git checkout over the working file).
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
F=dreamnav/supermimic/rep.py; KEEP=$(mktemp); cp "$F" "$KEEP"; trap 'cp "$KEEP" "$F"; rm -f "$KEEP"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' tests/test_sm_rep.py" 2>&1; }
fail=0
mutant() {  # name, expected red test, old (fixed string), new
  cp "$KEEP" "$F"
  python - "$F" "$3" "$4" <<'PY' || { echo "MUTANT $1: pattern not found exactly once"; fail=1; return; }
import sys
p, old, new = sys.argv[1:4]; s = open(p, encoding="utf-8", newline="").read()
assert s.count(old) == 1, s.count(old)
open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new))
PY
  out=$(PT)
  if echo "$out" | grep -q "FAILED tests/test_sm_rep.py::$2"; then echo "killed   $1 -> $2 ($(echo "$out" | grep -oE '[0-9]+ failed'))"
  else echo "SURVIVED $1 (expected $2 red)"; fail=1; fi
}
mutant c_sub_1          test_apply_prediction_c_only_on_pose              'DT_NAV, C_SUB, YAW_STEP = 0.1, 25 / 48, 0.6 / 60' 'DT_NAV, C_SUB, YAW_STEP = 0.1, 1.0, 0.6 / 60'
mutant c_sub_half       test_apply_prediction_c_only_on_pose              'DT_NAV, C_SUB, YAW_STEP = 0.1, 25 / 48, 0.6 / 60' 'DT_NAV, C_SUB, YAW_STEP = 0.1, 0.5, 0.6 / 60'
mutant c_on_velocity    test_apply_prediction_c_only_on_pose              'v_w = _to_world(Rm, v_b + dv_b)' 'v_w = _to_world(Rm, v_b + C_SUB * dv_b)'
mutant right_multiply   test_quat_integrate_is_world_frame_left_multiply  'quat_mul(dq, q)' 'quat_mul(q, dq)'
mutant five_yaw_steps   test_apply_prediction_yaw_target_six_steps        'for _ in range(6):' 'for _ in range(5):'
mutant wrap_drpy        test_yaw_err_wraps_drpy_does_not                  '        e - full[..., 13:16],' '        wrap(e - full[..., 13:16]),'
mutant rm_not_rmT       test_represent_yaw_90                             'return (Rm.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)' 'return (Rm @ v.unsqueeze(-1)).squeeze(-1)  # mutant'
mutant no_sqrt_half     test_loss_blocks_groups_and_weights               '.flatten(-2) * math.sqrt(0.5),' '.flatten(-2),'
mutant old_frame_vb     test_apply_prediction_reexpresses_velocity        '_to_body(Rn, v_w),' '_to_body(Rm, v_w),'
mutant swapped_return   test_apply_prediction_returns_aux_first           'return next_aux, next_rep' 'return next_rep, next_aux'
mutant pid_cols_swapped test_full_from_sim_layout                         'sim.rigid.ang_vel, sim.pid.last_rpy,
             sim.pid.integral_rpy_e, sim.yaw_target.unsqueeze(-1)]' 'sim.rigid.ang_vel, sim.pid.integral_rpy_e,
             sim.pid.last_rpy, sim.yaw_target.unsqueeze(-1)]'
cp "$KEEP" "$F"
out=$(PT); echo "restored: $(echo "$out" | grep -oE '[0-9]+ passed')"
exit $fail
