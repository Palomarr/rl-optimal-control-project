#!/usr/bin/env bash
# Phase 12r Part 2 T9 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# Each mutant runs only its named test (pytest.sh tails 15 lines, which can cut a FAILED line off a long list).
# The module is restored from a copy kept outside the repo (never git checkout over the working file).
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
M=dreamnav/supermimic/policy_learner.py
T=tests/test_sm_policy_learner.py
KM=$(mktemp); cp "$M" "$KM"
trap 'cp "$KM" "$M"; rm -f "$KM"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' $T${1:+::$1}" 2>&1; }
fail=0
mutant() {  # name, expected red test, old (fixed string), new
  cp "$KM" "$M"
  python - "$M" "$3" "$4" <<'PY' || { echo "MUTANT $1: pattern not found exactly once"; fail=1; return; }
import sys
p, old, new = sys.argv[1:4]; s = open(p, encoding="utf-8", newline="").read()
assert s.count(old) == 1, s.count(old)
open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new))
PY
  out=$(PT "$2")
  if echo "$out" | grep -qE "FAILED $T::$2( |$)"; then echo "killed   $1 -> $2 ($(echo "$out" | grep -oE '[0-9]+ failed'))"
  else echo "SURVIVED $1 (expected $2 red)"; fail=1; fi
}
GAE=test_gae_literal
GDEF=test_gae_defaults_are_099_095
SHAPE=test_critic_fit_target_shape
RET=test_return_literal_two_steps
DISC=test_return_discount_literal_three_steps
CLAMP=test_bootstrap_clamp_max_only
PERENV=test_bootstrap_is_per_env
BGRAD=test_bootstrap_grad_reaches_actor
FREEZE=test_actor_step_freezes_dynamics_and_restores
ALOSS=test_actor_loss_is_minus_mean_return
PERM=test_critic_fit_one_permutation_20_steps
FIXED=test_critic_targets_fixed_and_clamped
TLIT=test_critic_targets_literal_values_not_clamped
PRE=test_critic_obs_is_pre_step
MODE=test_actor_runs_in_train_mode_dynamics_in_eval
VCLIP=test_actor_value_clip_applied_with_generator_params
BETAS=test_optimizer_betas_and_lr
ASTEP='        norm = optimize_step(self.actor_optimizers, loss, self.actor.parameters(), max_norm=1.0, clip_value=0.1)
'
CSTEP='optimize_step(self.critic_optimizers, value_loss, self.critic.parameters(), max_norm=1.0)'
# --- the plan's eleven ---
mutant no_unsqueeze      $GAE   '    rewards = rewards.unsqueeze(-1)
    dones = dones.unsqueeze(-1)
' ''
mutant survival_first    $RET   '            ret = ret + self.gamma ** t * survival * reward
            survival = survival * (1.0 - prob)
' '            survival = survival * (1.0 - prob)
            ret = ret + self.gamma ** t * survival * reward
'
mutant clamp_both_sides  $CLAMP '.clamp(max=V_MAX).squeeze(-1)' '.clamp(min=-V_MAX, max=V_MAX).squeeze(-1)'
mutant bootstrap_detach  $BGRAD 'self.value(obs["critic"]).clamp' 'self.value(obs["critic"].detach()).clamp'
mutant gamma_h_minus_1   $RET   'self.gamma ** self.horizon * value' 'self.gamma ** (self.horizon - 1) * value'
mutant perm_per_epoch    $PERM  '        for _ in range(5):
' '        for _ in range(5):
            perm = torch.randperm(x.shape[0] // 4 * 4, generator=self.generator).to(x.device)
'
mutant targets_per_epoch $FIXED '        for _ in range(5):
' '        for _ in range(5):
            with torch.no_grad():
                returns = gae_returns(self.value(x).view_as(values), last_value, rewards, dones, self.gamma,
                                      self.lam).clamp(max=V_MAX).flatten(0, 1)
'
mutant values_clamped    $TLIT  '            values = self.value(x)
' '            values = self.value(x).clamp(max=V_MAX)
'
mutant critic_fit_first  $ALOSS "$ASTEP" ''
mutant critic_fit_first2 $ALOSS "$ASTEP"'        self.dynamics.requires_grad_(True)
        self.critic.requires_grad_(True)
' '        self.dynamics.requires_grad_(True)
        self.critic.requires_grad_(True)
        for _ in range(1):
            optimize_step(self.critic_optimizers, (self.value(obs["critic"].detach()) ** 2).mean(), self.critic.parameters(), max_norm=1.0)
        self.critic.requires_grad_(False)
'"$ASTEP"'        self.critic.requires_grad_(True)
'
mutant critic_value_clip $PERM  "$CSTEP" 'optimize_step(self.critic_optimizers, value_loss, self.critic.parameters(), max_norm=1.0, clip_value=0.1)'
mutant loss_sum          $ALOSS 'loss = (-ret).mean()' 'loss = (-ret).sum()'
# --- added ---
mutant done_masks_reward $GAE   'delta = rewards[t] + nd * gamma * nv - values[t]' 'delta = nd * (rewards[t] + gamma * nv) - values[t]'
mutant gae_lam_default   $GDEF  'dones, gamma=0.99, lam=0.95):' 'dones, gamma=0.99, lam=0.9):'
mutant gae_next_is_last  $GAE   '        nv = values[t]
' ''
mutant post_step_obs     $PRE   'rollout.append((obs["critic"].detach(),' 'rollout.append((nxt["critic"].detach(),'
mutant no_actor_train    $MODE  '        self.actor.train()
' ''
mutant no_dynamics_eval  $MODE  '        self.dynamics.eval()
' ''
mutant reset_args        $MODE  'self.env.reset(start, history, pad)' 'self.env.reset(start)'
mutant dyn_not_frozen    $FREEZE '        self.dynamics.requires_grad_(False)
' ''
mutant critic_not_frozen $FREEZE '        self.critic.requires_grad_(False)
' ''
mutant dyn_not_restored  $FREEZE '        self.dynamics.requires_grad_(True)
' ''
mutant critic_not_restored $PERM '        self.critic.requires_grad_(True)
' ''
mutant actor_no_value_clip $VCLIP 'max_norm=1.0, clip_value=0.1)' 'max_norm=1.0)'
mutant actor_betas       $BETAS 'lr, betas=(0.9, 0.95), device=device)' 'lr, device=device)'
mutant global_rng_perm   $PERM  '// 4 * 4, generator=self.generator)' '// 4 * 4)'
mutant no_shuffle        $PERM  'torch.randperm(x.shape[0] // 4 * 4, generator=self.generator)' 'torch.arange(x.shape[0] // 4 * 4)'
mutant no_discount       $DISC  'self.gamma ** t * survival * reward' 'survival * reward'
mutant targets_unclamped $FIXED 'self.gamma, self.lam).clamp(max=V_MAX)' 'self.gamma, self.lam)'
mutant last_value_reused $FIXED 'last_value = self.value(obs["critic"].detach())' 'last_value = values[-1]'
mutant value_loss_last   $PERM  'torch.stack(losses).mean().item(), "Policy/term' 'losses[-1].item(), "Policy/term'
mutant no_squeeze        $PERENV '.clamp(max=V_MAX).squeeze(-1)' '.clamp(max=V_MAX)'
mutant returns_flat_1d   $SHAPE '        returns = returns.flatten(0, 1)
' '        returns = returns.flatten()
'
mutant five_epochs_4     $PERM  'for _ in range(5):' 'for _ in range(4):'
mutant term_prob_last    $RET   '"Policy/term_prob": dones.mean().item()' '"Policy/term_prob": dones[-1].mean().item()'
cp "$KM" "$M"
echo "restored: $(PT | grep -oE '[0-9]+ passed')"
exit $fail
