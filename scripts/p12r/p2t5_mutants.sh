#!/usr/bin/env bash
# Phase 12r Part 2 T5 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# The modules are restored from copies kept outside the repo (never git checkout over the working files).
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
N=dreamnav/supermimic/nets.py; O=dreamnav/supermimic/optim.py
KN=$(mktemp); KO=$(mktemp); cp "$N" "$KN"; cp "$O" "$KO"
trap 'cp "$KN" "$N"; cp "$KO" "$O"; rm -f "$KN" "$KO"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' tests/test_sm_nets.py tests/test_sm_optim.py" 2>&1; }
fail=0
mutant() {  # name, file, expected red test (file::name), old (fixed string), new
  cp "$KN" "$N"; cp "$KO" "$O"
  python - "$2" "$4" "$5" <<'PY' || { echo "MUTANT $1: pattern not found exactly once"; fail=1; return; }
import sys
p, old, new = sys.argv[1:4]; s = open(p, encoding="utf-8", newline="").read()
assert s.count(old) == 1, s.count(old)
open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new))
PY
  out=$(PT)
  if echo "$out" | grep -q "FAILED tests/$3"; then echo "killed   $1 -> $3 ($(echo "$out" | grep -oE '[0-9]+ failed'))"
  else echo "SURVIVED $1 (expected $3 red)"; fail=1; fi
}
SPLIT=test_sm_optim.py::test_optimizer_split_literal
CLIP=test_sm_optim.py::test_actor_clip_order
RAW=test_sm_nets.py::test_dynamics_input_is_raw_action
GRU=test_sm_nets.py::test_gru_dynamics_returns_aux_first_and_zero_head
ACT=test_sm_nets.py::test_actor_forward_literal
mutant slice_keep_last   "$O" $SPLIT '[1:-1]' '[1:]'
mutant slice_keep_first  "$O" $SPLIT '[1:-1]' '[:-1]'
mutant adamw             "$O" $SPLIT 'torch.optim.Adam(' 'torch.optim.AdamW('
mutant muon_defaults     "$O" $SPLIT 'lr=lr, weight_decay=0.1, momentum=0.95, nesterov=True,
                            adjust_lr_fn="match_rms_adamw")' 'lr=lr)'
mutant betas_ignored     "$O" test_sm_optim.py::test_actor_adam_betas 'betas=betas, **extra' 'betas=(0.9, 0.999), **extra'
mutant clip_order        "$O" $CLIP '    norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
    if clip_value > 0:
        torch.nn.utils.clip_grad_value_(params, clip_value)' '    if clip_value > 0:
        torch.nn.utils.clip_grad_value_(params, clip_value)
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm)'
mutant no_list_params    "$O" $CLIP '    params = list(params)
' ''
mutant no_zero_grad      "$O" $CLIP 'opt.zero_grad(set_to_none=True)' 'pass  # mutant'
mutant one_step_only     "$O" test_sm_optim.py::test_optimize_step_no_value_clip_by_default '    for opt in optimizers:
        opt.step()' '    optimizers[0].step()'
mutant clamp_before_net  "$N" $RAW 'x = torch.cat([self.state_norm(rep), self.action_norm(action * self.action_scale)], dim=-1)' 'x = torch.cat([self.state_norm(rep), self.action_norm(action.clamp(-1, 1) * self.action_scale)], dim=-1)'
mutant scale_dropped     "$N" $RAW 'x = torch.cat([self.state_norm(rep), self.action_norm(action * self.action_scale)], dim=-1)' 'x = torch.cat([self.state_norm(rep), self.action_norm(action)], dim=-1)'
mutant a3_not_clamped    "$N" $RAW 'pred, action[..., 3].clamp(-1, 1)), None)' 'pred, action[..., 3]), None)'
mutant return_swapped    "$N" test_sm_nets.py::test_dynamics_returns_aux_first 'pred, action[..., 3].clamp(-1, 1)), None)' 'pred, action[..., 3].clamp(-1, 1))[::-1], None)'
mutant gru_clamp_before  "$N" $GRU 'a = self.action_norm(action * self.action_scale)' 'a = self.action_norm(action.clamp(-1, 1) * self.action_scale)'
mutant gru_scale_dropped "$N" $GRU 'a = self.action_norm(action * self.action_scale)' 'a = self.action_norm(action)'
mutant gru_a3_not_clamped "$N" $GRU 'pred, action[..., 3].clamp(-1, 1)), h)' 'pred, action[..., 3]), h)'
mutant gru_return_swapped "$N" $GRU 'pred, action[..., 3].clamp(-1, 1)), h)' 'pred, action[..., 3].clamp(-1, 1))[::-1], h)'
mutant gru_hidden_dropped "$N" test_sm_nets.py::test_gru_hidden_threads '[:, None], hidden)' '[:, None], None)'
mutant tanh_dropped      "$N" $ACT 'z = torch.tanh(self.encoder(self.goal_norm(goal)))' 'z = self.encoder(self.goal_norm(goal))'
mutant tanh_on_action    "$N" $ACT 'return self.decoder(torch.cat([z, self.obs_norm(obs)], dim=-1))' 'return torch.tanh(self.decoder(torch.cat([z, self.obs_norm(obs)], dim=-1)))'
mutant no_layernorm      "$N" test_sm_nets.py::test_build_mlp_layout 'nn.Linear(width, h), nn.LayerNorm(h), nn.GELU()' 'nn.Linear(width, h), nn.GELU()'
mutant critic_width      "$N" test_sm_nets.py::test_critic_width 'build_mlp(53, hidden, 1)' 'build_mlp(50, hidden, 1)'
cp "$KN" "$N"; cp "$KO" "$O"
out=$(PT); echo "restored: $(echo "$out" | grep -oE '[0-9]+ passed')"
exit $fail
