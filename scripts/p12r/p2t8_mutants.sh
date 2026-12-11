#!/usr/bin/env bash
# Phase 12r Part 2 T8 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# The module is restored from a copy kept outside the repo (never git checkout over the working file).
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
M=dreamnav/supermimic/wm_learner.py
KM=$(mktemp); cp "$M" "$KM"
trap 'cp "$KM" "$M"; rm -f "$KM"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' tests/test_sm_wm_learner.py" 2>&1; }
fail=0
mutant() {  # name, expected red test, old (fixed string), new
  cp "$KM" "$M"
  python - "$M" "$3" "$4" <<'PY' || { echo "MUTANT $1: pattern not found exactly once"; fail=1; return; }
import sys
p, old, new = sys.argv[1:4]; s = open(p, encoding="utf-8", newline="").read()
assert s.count(old) == 1, s.count(old)
open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new))
PY
  out=$(PT)
  if echo "$out" | grep -qE "FAILED tests/test_sm_wm_learner.py::$2( |$)"; then echo "killed   $1 -> $2 ($(echo "$out" | grep -oE '[0-9]+ failed'))"
  else echo "SURVIVED $1 (expected $2 red)"; fail=1; fi
}
ACT=test_wm_rollout_uses_actions_0_to_6
GRAD=test_wm_rollout_grad_reaches_step0_through_step6
F0=test_wm_rollout_starts_from_frame0_only
LIT=test_wm_loss_value_literal
ABS=test_wm_loss_is_on_absolute_state
TEN=test_wm_update_ten_steps
GRU=test_gru_wm_window_zero_hidden
NORM=test_wm_update_does_not_touch_normalisers
CLIP=test_wm_update_passes_max_norm_one
CALL='self.dynamics(rep, action[:, k], aux, hidden)'
# --- the plan's seven ---
mutant range_8          $ACT  'for k in range(7):' 'for k in range(8):'
mutant rep_detached     $GRAD "$CALL" 'self.dynamics(rep.detach(), action[:, k], aux, hidden)'
mutant teacher_forcing  $F0   '            reps.append(rep)' '            reps.append(rep)
            rep = represent(full[:, k + 1])'
mutant loss_on_deltas   $ABS  '        pr = loss_blocks(pred_rep, pred_aux)' '        prev = loss_blocks(represent(full[:, :-1]), extract_aux(full[:, :-1]))
        gt = {name: gt[name] - prev[name] for name in gt}
        pr = loss_blocks(pred_rep, pred_aux)'
mutant no_width_weight  $LIT  ' * self.widths[name] for name in self.widths)
        return total / sum(self.widths.values()), mse' ' for name in self.widths)
        return total / len(self.widths), mse'
mutant weight_1_nominal $LIT  '1.0 / nominal ** 2' '1.0 / nominal'
mutant max_norm_omitted $CLIP 'optimize_step(self.optimizers, loss, params, max_norm=1.0)' 'optimize_step(self.optimizers, loss, params)'
# --- added ---
mutant hidden_dropped   $GRU  "$CALL" 'self.dynamics(rep, action[:, k], aux, None)'
mutant action_k_plus_1  $ACT  "$CALL" 'self.dynamics(rep, action[:, k + 1], aux, hidden)'
mutant start_frame_1    $F0   'represent(full[:, 0]), extract_aux(full[:, 0]), None' 'represent(full[:, 1]), extract_aux(full[:, 1]), None'
mutant aux_teacher      $F0   '            reps.append(rep)' '            reps.append(rep)
            aux = extract_aux(full[:, k + 1])'
mutant target_off_one   $ABS  'gt = loss_blocks(represent(full[:, 1:]), extract_aux(full[:, 1:]))' 'gt = loss_blocks(represent(full[:, :-1]), extract_aux(full[:, :-1]))'
mutant mse_sum          $LIT  '** 2).mean() for name' '** 2).sum() for name'
mutant norm_updated     $NORM '            pred_aux, pred_rep = self.rollout(batch["full"], batch["action"])' '            self.dynamics.state_norm.update(represent(batch["full"][:, 0]))
            pred_aux, pred_rep = self.rollout(batch["full"], batch["action"])'
mutant no_train_mode    $NORM '        self.dynamics.train()' '        pass'
mutant logs_weighted    $TEN  '*[mse[name].detach() for name in self.widths]' '*[(mse[name] * self.weights[name]).detach() for name in self.widths]'
mutant one_step_total   $TEN  '        for batch in batches:' '        for batch in batches[:1]:'
mutant grad_norm_last   $TEN  'out = {"Loss/state": mean[0], "WM/grad_norm": mean[1]}' 'out = {"Loss/state": mean[0], "WM/grad_norm": 0.0}'
cp "$KM" "$M"
echo "restored: $(PT | grep -oE '[0-9]+ passed')"
exit $fail
