#!/usr/bin/env bash
# Phase 12r Part 2 T12 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# Each mutant runs only its named test. The modules are restored from copies kept outside the repo.
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
AP=dreamnav/supermimic/actor_policy.py
PG=dreamnav/supermimic/ppo_gpu.py
TA=tests/test_sm_actor_policy.py
TP=tests/test_sm_ppo_gpu.py
KD=$(mktemp -d); cp "$AP" "$KD/actor_policy.py"; cp "$PG" "$KD/ppo_gpu.py"
restore() { cp "$KD/actor_policy.py" "$AP"; cp "$KD/ppo_gpu.py" "$PG"; }
trap 'restore; rm -rf "$KD"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' $*" 2>&1; }
fail=0
apply() {  # file old new [old new ...]: fixed strings, each must occur exactly once when applied
  python - "$@" <<'PY'
import sys
p, pairs = sys.argv[1], sys.argv[2:]
s = open(p, encoding="utf-8", newline="").read()
for old, new in zip(pairs[::2], pairs[1::2]):
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="").write(s)
PY
}
mutant() {  # name, module, test file, expected red test, old, new [old new ...]
  local name=$1 mod=$2 tf=$3 t=$4; shift 4
  restore
  apply "$mod" "$@" || { echo "MUTANT $name: pattern not found exactly once"; fail=1; return; }
  out=$(PT "$tf::$t")
  if echo "$out" | grep -qE "FAILED $tf::$t( |$)"; then echo "killed   $name -> $t"
  else echo "SURVIVED $name (expected $t red)"; fail=1; fi
}
HYP=test_ppo_gpu_hyperparameters
USES=test_ppo_gpu_uses_sampler
RES=test_ppo_gpu_resume_does_not_reset_env
BIT=test_ppo_gpu_resume_bit_identical
# ---- the plan's 6
mutant norm_reward $PG $TP $HYP 'VecNormalize(base, norm_obs=True, norm_reward=False)' 'VecNormalize(base, norm_obs=True, norm_reward=True)'
mutant save_boundary_before $PG $TP test_ppo_save_schedule 'return [-(-int(t) // rollout) * rollout for t in s_saves]' 'return [int(t) // rollout * rollout for t in s_saves]'
mutant actor_clamp $AP $TA test_actor_policy_fn_no_clamp 'action = actor(x, x[:, 41:44])[0]' 'action = actor(x, x[:, 41:44])[0].clamp(-1.0, 1.0)'
mutant sampler_not_attached $PG $TP $USES '    sim.reset_sampler = ReturnSampler(pool, n_envs, seed=seed + 2, device=device)
' ''
mutant post_step_bin $PG $TP $USES '        bin = route_bin(sim.reset_sampler.leg_len[sim.layout_index], sim.goal_index, sim.tracker_arc)
        obs, policy_obs, reward, terminated, truncated, info = self.sim.step(self._actions)
' '        obs, policy_obs, reward, terminated, truncated, info = self.sim.step(self._actions)
        bin = route_bin(sim.reset_sampler.leg_len[sim.layout_index], sim.goal_index, sim.tracker_arc)
'
mutant last_obs_not_restored $PG $TP $RES '        ppo._last_obs = state["last_obs"].numpy().copy()
' ''
# ---- added
mutant actor_goal_slice $AP $TA test_actor_policy_fn_matches_module 'actor(x, x[:, 41:44])[0]' 'actor(x, x[:, 40:43])[0]'
mutant actor_goal_zero $AP $TA test_actor_policy_fn_goal_is_obs_41_44 'actor(x, x[:, 41:44])[0]' 'actor(x, torch.zeros_like(x[:, 41:44]))[0]'
# actor_train_mode (.eval() -> .train()) is equivalent and not run: MultiEncoderAE.forward never calls
# EmpiricalNormalization.update, and the actor has no dropout or batch norm.
mutant record_flags_swapped $PG $TP $USES 'record(bin, reward, info["collision"], info["success"], truncated)' 'record(bin, reward, info["success"], info["collision"], truncated)'
mutant record_terminated $PG $TP $USES 'record(bin, reward, info["collision"], info["success"], truncated)' 'record(bin, reward, info["collision"], info["success"], terminated)'
mutant sampler_seed $PG $TP $USES 'seed=seed + 2, device=device)' 'seed=seed, device=device)'
mutant batch_size $PG $TP $HYP 'batch_size=512' 'batch_size=256'
mutant n_steps $PG $TP $HYP 'N_STEPS = 24' 'N_STEPS = 16'
mutant raw_obs $PG $TP $HYP 'VecMonitor(SamplerVecEnv(sim, use_policy_obs=True))' 'VecMonitor(SamplerVecEnv(sim, use_policy_obs=False))'
mutant save_every_rollout $PG $TP test_ppo_gpu_saves_only_at_scheduled_boundaries 'if ppo.num_timesteps in saves:' 'if True:'
mutant infos_copied_wrong $PG $TP test_sampler_vecenv_matches_parent_outputs 'bool(truncated[i] and not terminated[i])' 'bool(truncated[i])'
mutant actions_not_cleared $PG $TP test_sampler_vecenv_matches_parent_outputs '        self._actions = None
        if self.use_policy_obs:' '        if self.use_policy_obs:'
mutant no_sim_restore $PG $TP $BIT '        sim.set_state(state["sim"])
' ''
mutant no_sampler_restore $PG $TP $BIT '        sim.reset_sampler.load_state_dict(state["sampler"])
' ''
mutant no_rng_restore $PG $TP $BIT '        _set_rng_state(state["rng"], ppo.device)
    while' '    while'
mutant fresh_vecnormalize_on_resume $PG $TP $BIT '        with open(ckpt / "vecnormalize.pkl", "rb") as f:
            venv = pickle.load(f)
        venv.set_venv(base)
' '        venv = VecNormalize(base, norm_obs=True, norm_reward=False)
'
# episode_starts_not_restored (restore -> np.ones) is equivalent and not run: SB3's RolloutBuffer GAE reads only
# episode_starts[step + 1], so the first row of a rollout (the restored value) never reaches the returns.
mutant wall_not_cumulative $PG $TP $RES 'wall_s = float(json.loads((ckpt / "training.json").read_text(encoding="utf-8"))["wall_s"])' 'wall_s = -1e9'
mutant resume_ignored $PG $TP $RES 'ckpt = latest_checkpoint(out) if resume else None' 'ckpt = None'
mutant score_unnormalised $PG $TP test_ppo_gpu_score_matches_policy_fn 'x = torch.clamp(x, -clip, clip).float()' 'x = policy_obs.to(device).float()'
restore
echo "restored: $(PT $TA $TP | grep -oE '[0-9]+ passed')"
exit $fail
