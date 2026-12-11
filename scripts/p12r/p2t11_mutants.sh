#!/usr/bin/env bash
# Phase 12r Part 2 T11 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# Each mutant runs only its named test. The module is restored from a copy kept outside the repo.
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
RUN=dreamnav/supermimic/runner.py
T=tests/test_sm_runner.py
KD=$(mktemp -d); cp "$RUN" "$KD/runner.py"
restore() { cp "$KD/runner.py" "$RUN"; }
trap 'restore; rm -rf "$KD"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' $*" 2>&1; }
fail=0
apply() {  # old new [old new ...]: fixed strings, each must occur exactly once when applied
  python - "$RUN" "$@" <<'PY'
import sys
p, pairs = sys.argv[1], sys.argv[2:]
s = open(p, encoding="utf-8", newline="").read()
for old, new in zip(pairs[::2], pairs[1::2]):
    assert s.count(old) == 1, (s.count(old), old)
    s = s.replace(old, new)
open(p, "w", encoding="utf-8", newline="").write(s)
PY
}
mutant() {  # name, expected red test, old, new [old new ...]
  local name=$1 t=$2; shift 2
  restore
  apply "$@" || { echo "MUTANT $name: pattern not found exactly once"; fail=1; return; }
  out=$(PT "$T::$t")
  if echo "$out" | grep -qE "FAILED $T::$t( |$)"; then echo "killed   $name -> $t"
  else echo "SURVIVED $name (expected $t red)"; fail=1; fi
}
equivalent() {  # name, old, new: the whole file must stay green
  local name=$1; shift
  restore
  apply "$@" || { echo "MUTANT $name: pattern not found exactly once"; fail=1; return; }
  out=$(PT "$T")
  if echo "$out" | grep -qE "failed|error"; then echo "KILLED   $name (was recorded as equivalent)"; fail=1
  else echo "equivalent $name ($(echo "$out" | grep -oE '[0-9]+ passed'))"; fi
}
RESUME=test_resume_bit_identical
PERIODIC=test_resume_from_periodic_save
ROW=test_replay_row_after_done_is_post_reset
BEFORE=test_collection_action_before_normaliser_update
SCHED=test_save_schedule
# --- the plan's thirteen ---
mutant iteration_after_save $PERIODIC '            self.iteration = it + 1
' '' '            limit = cfg.wall_limit_s' '            self.iteration = it + 1
            limit = cfg.wall_limit_s'
mutant norms_eval_in_flush $BEFORE '        for n in self.norms:
            n.train()
' ''
mutant heldout_training_gen test_heldout_does_not_change_training ', generator=self.heldout_gen)' ')'
mutant flush_before_action $BEFORE '        self.actor.obs_norm.update(policy_obs)
' '' '            action = self.actor(policy_obs, policy_obs[:, 41:44]).float()
            _, self.policy_obs' '            self.actor.obs_norm.train()
            self.actor.obs_norm.update(policy_obs)
            self.actor.obs_norm.eval()
            action = self.actor(policy_obs, policy_obs[:, 41:44]).float()
            _, self.policy_obs'
mutant post_step_state $ROW '            row.update(action=action,' '            row["full"] = full_from_sim(sim)
            row.update(action=action,'
mutant clipped_action $ROW 'row.update(action=action,' 'row.update(action=action.clamp(-1.0, 1.0),'
mutant start_before_wm test_round_order '            start = {k: v[:, 0] for k, v in self.replay.sample(1, cfg.policy_batch).items()}' '            start = early' '        self.wm_log = self.wm_learner.update(batches)' '        early = {k: v[:, 0] for k, v in self.replay.sample(1, cfg.policy_batch).items()}
        self.wm_log = self.wm_learner.update(batches)'
mutant no_guard test_rounds_before_8_are_lost '                if self.replay.num_transitions < cfg.wm_horizon:
                    continue
' ''
equivalent ratio_it_plus_1 'self.ratio(it)' 'self.ratio(it + 1)'
mutant no_opt_resume $RESUME 'opt.load_state_dict(sd)' 'pass'
mutant no_sampler_resume $RESUME '            self.sampler.load_state_dict(state["sampler"])
' ''
mutant score_shares_gen test_scoring_does_not_change_training '            _write_json(d / "score.json",' '            torch.randint(0, 2, (1,), generator=self.sim.generator)
            _write_json(d / "score.json",'
mutant save_at_last $SCHED 'if it % cfg.save_interval == 0:' 'if it % cfg.save_interval == cfg.save_interval - 1:'
# --- added ---
mutant no_log_truncate $PERIODIC 'if json.loads(x)["iteration"] < self.iteration' 'if True'
mutant no_replay_resume $RESUME '        self.replay.load_state_dict(state["replay"])
' ''
mutant no_ratio_resume $RESUME '        self.ratio.load_state_dict(state["ratio"])
' ''
mutant no_policy_gen_resume $RESUME '        learner.generator.set_state(state["policy_gen"])
' ''
mutant no_sim_resume $RESUME '            self.sim.set_state(state["sim"])
' ''
mutant no_policy_obs_resume $RESUME '            self.policy_obs = state["policy_obs"].to(self.device).clone()
' ''
mutant norms_left_in_train test_normalisers_keep_updating_after_rounds '        self.actor.goal_norm.update(policy_obs[:, 41:44])
        for n in self.norms:
            n.eval()
' '        self.actor.goal_norm.update(policy_obs[:, 41:44])
'
mutant snapshot_past_until $SCHED ' and it <= cfg.snapshot_until' ''
mutant gru_start_first_frame test_gru_round_uses_causal_history 'start = {k: v[:, -1] for k, v in hist.items()}' 'start = {k: v[:, 0] for k, v in hist.items()}'
mutant heldout_not_skipped test_wm_heldout_written 'if self.replay.num_transitions >= 8:' 'if True:'
mutant imagined_from_iteration test_log_jsonl_fields 'return self.rounds * self.cfg.policy_batch' 'return self.iteration * self.cfg.policy_batch'
mutant score_random_reset test_scoring_starts_at_course_start '_, pobs = sim.reset(torch.arange(n, device=sim.device))' '_, pobs = sim.reset()'
mutant no_wall_limit test_wall_limit_stops_and_saves_resume 'limit = cfg.wall_limit_s > 0 and' 'limit = cfg.wall_limit_s < 0 and'
restore
echo "restored: $(PT $T | grep -oE '[0-9]+ passed')"
exit $fail
