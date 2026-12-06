#!/usr/bin/env bash
# Phase 12r Part 2 T7 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# The module is restored from a copy kept outside the repo (never git checkout over the working file).
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
M=dreamnav/supermimic/imagine.py
K=$(mktemp); cp "$M" "$K"
trap 'cp "$K" "$M"; rm -f "$K"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' tests/test_sm_imagine.py" 2>&1; }
fail=0
mutant() {  # name, expected red test, old (fixed string), new
  cp "$K" "$M"
  python - "$M" "$3" "$4" <<'PY' || { echo "MUTANT $1: pattern not found exactly once"; fail=1; return; }
import sys
p, old, new = sys.argv[1:4]; s = open(p, encoding="utf-8", newline="").read()
assert s.count(old) == 1, s.count(old)
open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new))
PY
  out=$(PT)
  if echo "$out" | grep -qE "FAILED tests/test_sm_imagine.py::$2( |$)"; then echo "killed   $1 -> $2 ($(echo "$out" | grep -oE '[0-9]+ failed'))"
  else echo "SURVIVED $1 (expected $2 red)"; fail=1; fi
}
LIT=test_imagine_reward_literal
ADV=test_imagine_goal_advance
HOT=test_critic_obs_goal_index_onehot
# the plan's 16
mutant raw_action_smooth    $LIT '((a_c - self.last_action) ** 2)' '((action - self.last_action) ** 2)'
mutant clipped_into_dyn     $LIT 'self.dynamics(self.rep, action, self.aux, self.hidden)' 'self.dynamics(self.rep, a_c, self.aux, self.hidden)'
mutant d_after_new_goal     $ADV 'd_after = (old_goal - pos).norm(dim=-1)' 'd_after = (self.goals[li, (self.goal_index + 1).clamp(max=2)] - pos).norm(dim=-1)'
mutant reached_no_gate      $ADV 'reached = (d_after.detach() < cfg.goal_radius) & (self.goal_index < 3)' 'reached = d_after.detach() < cfg.goal_radius'
mutant p_succ_gate_dropped  test_p_succ_literal '
                  * (self.goal_index >= 2).float())' ')'
mutant critic_world_sub     test_critic_obs_subgoal_is_body_frame 'critic = torch.cat([rep, sub_body, lidar, leg_onehot], dim=-1)' 'critic = torch.cat([rep, sub, lidar, leg_onehot], dim=-1)'
mutant onehot_pre_step      $HOT 'leg_onehot = F.one_hot(legc, 3).float()' 'leg_onehot = F.one_hot((self.goal_index - self.last_terms["reached"].long() if self.last_terms else self.goal_index).clamp(max=2), 3).float()'
mutant onehot_tracker_leg   $HOT 'leg_onehot = F.one_hot(legc, 3).float()' 'leg_onehot = F.one_hot(self.tracker_leg.clamp(0, 2), 3).float()'
mutant onehot_before_lidar  $HOT 'critic = torch.cat([rep, sub_body, lidar, leg_onehot], dim=-1)' 'critic = torch.cat([rep, sub_body, leg_onehot, lidar], dim=-1)'
mutant soft_bonus           test_reached_bonus_has_no_grad 'cfg.goal_bonus * reached.float())' 'cfg.goal_bonus * torch.sigmoid((cfg.goal_radius - d_after) / s) * (self.goal_index < 3).float())'
mutant tracker_leg_stale    $ADV 'self.tracker_leg = torch.where(on, self.goal_index, self.tracker_leg)' 'pass  # mutant'
mutant pos_not_detached     test_subgoal_grad_is_minus_identity 'goal, pos.detach(), start_arc)' 'goal, pos, start_arc)'
mutant last_action_detached test_last_action_not_detached 'self.last_action = a_c' 'self.last_action = a_c.detach()'
mutant p_coll_contact_only  test_term_prob_combination 'p_coll = 1 - (1 - p_bounds) * (1 - p_contact)' 'p_coll = p_contact'
mutant plus_collision       test_term_prob_bounds '- cfg.collision_weight * p_coll' '+ cfg.collision_weight * p_coll'
mutant d_after_pre_step     test_imagine_step_constant_velocity 'd_after = (old_goal - pos).norm(dim=-1)' 'd_after = d_before'
# extra (Claude)
mutant lidar_grad_ignored   test_step_grad_reaches_action 'return lidar if self.lidar_grad else lidar.detach()' 'return lidar'
mutant lidar_not_grad_safe  test_step_grad_reaches_action 'geometry.lidar_ranges_grad(' 'geometry.lidar_ranges('
mutant pad_ignored          test_gru_burn_in_changes_hidden_not_state 'hidden = torch.where(pad[:, j][None, :, None], old, new)' 'hidden = new'
mutant burn_in_last_frame   test_gru_burn_in_changes_hidden_not_state 'range(history["full"].shape[1] - 1)' 'range(history["full"].shape[1])'
mutant reset_keeps_graph    test_reset_detaches 'full = batch["full"].detach().float()' 'full = batch["full"].float()'
mutant prev_action_graph    test_reset_detaches 'self.last_action = batch["prev_action"].detach().float()' 'self.last_action = batch["prev_action"].float()'
mutant arc_not_restarted    $ADV 'start_arc = torch.where(self.goal_index != self.tracker_leg, torch.zeros_like(self.tracker_arc),
                                self.tracker_arc)' 'start_arc = self.tracker_arc'
mutant sub_is_goal          test_imagined_obs_equals_sim_obs_on_replay_rows 'sub = torch.where(on[:, None], point.float() - pos, goal - pos)' 'sub = goal - pos'
mutant clearance_dropped    test_term_prob_bounds '- cfg.clearance_weight * clear' '- 0.0 * clear'
mutant no_contact_shrink    test_term_prob_contact_monotone 'p_contact = torch.sigmoid((geometry.DELTA - cl) / s)' 'p_contact = torch.sigmoid((geometry.DELTA - cl - 0.02) / s)'
mutant bounds_y_no_margin   test_term_prob_combination 'Z_LOW - pos[:, 2], pos[:, 2] - Z_HIGH]' 'pos[:, 2] - Z_HIGH]'
cp "$K" "$M"
out=$(PT); echo "restored: $(echo "$out" | grep -oE '[0-9]+ passed')"
exit $fail
