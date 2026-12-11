#!/usr/bin/env bash
# Phase 12r Part 2 T10 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# Each mutant runs only its named test (pytest.sh tails 15 lines, which can cut a FAILED line off a long list).
# The modules are restored from copies kept outside the repo (never git checkout over the working files).
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
RATIO=dreamnav/supermimic/ratio.py
SAMP=dreamnav/supermimic/reset_sampler.py
SIM=dreamnav/gpusim/sim.py
TR=tests/test_sm_ratio.py
TS=tests/test_sm_reset_sampler.py
TH=tests/test_sm_sim_hook.py
KD=$(mktemp -d); cp "$RATIO" "$KD/ratio.py"; cp "$SAMP" "$KD/reset_sampler.py"; cp "$SIM" "$KD/sim.py"
restore() { cp "$KD/ratio.py" "$RATIO"; cp "$KD/reset_sampler.py" "$SAMP"; cp "$KD/sim.py" "$SIM"; }
trap 'restore; rm -rf "$KD"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' $*" 2>&1; }
fail=0
mutant() {  # name, module, test file, expected red test, old (fixed string), new
  restore
  python - "$2" "$5" "$6" <<'PY' || { echo "MUTANT $1: pattern not found exactly once"; fail=1; return; }
import sys
p, old, new = sys.argv[1:4]; s = open(p, encoding="utf-8", newline="").read()
assert s.count(old) == 1, s.count(old)
open(p, "w", encoding="utf-8", newline="").write(s.replace(old, new))
PY
  out=$(PT "$3::$4")
  if echo "$out" | grep -qE "FAILED $3::$4( |$)"; then echo "killed   $1 -> $4 ($(echo "$out" | grep -oE '[0-9]+ failed'))"
  else echo "SURVIVED $1 (expected $4 red)"; fail=1; fi
}
FIRE=test_ratio_firing_steps
TOUT=test_sampler_returns_timeout_uses_own_bin
RLIT=test_sampler_returns_literal
ONE=test_sampler_one_sample_per_env_episode_bin
FLAGS=test_record_maps_the_flags
DPROB=test_draw_follows_probs_and_seed
DLIT=test_sampler_distribution_literal
RT=test_sampler_state_roundtrip
FIELDS=test_reset_rows_override_fields
USES=test_sim_reset_uses_sampler
# --- the plan's nine ---
mutant timeout_next_bin   $SAMP $TS $TOUT '        done = self.ring_terminated | self.ring_clip_end | self.ring_timed_out
' '        shifted = torch.cat([own[:, 1:], own[:, -1:]], dim=1)
        next_value = torch.where(self.ring_timed_out, shifted, next_value)
        done = self.ring_terminated | self.ring_clip_end | self.ring_timed_out
'
mutant first_call_zero    $RATIO $TR $FIRE '            return 1
' '            return 0
'
mutant prev_is_step       $RATIO $TR $FIRE 'self.prev += repeats / self.ratio' 'self.prev = step'
mutant sampler_in_reset   $SIM $TH test_sim_reset_call_ignores_sampler '            self.reset_rows(every, layout_index)
' '            override = self.reset_sampler.draw(every, layout_index) if self.reset_sampler is not None else None
            self.reset_rows(every, layout_index, start_override=override)
'
mutant leg_left_minus_1   $SIM $TH $FIELDS '                self.tracker_leg = torch.where(m, leg, self.tracker_leg)
' ''
mutant success_terminates $SAMP $TS $RLIT 'torch.where(self.ring_terminated, torch.zeros_like(own), next_value)' 'torch.where(self.ring_terminated | self.ring_clip_end, torch.zeros_like(own), next_value)'
mutant effort_reset       $SAMP $TS test_sampler_effort_accumulates 'self.effort += focus.square()' 'self.effort = focus.square()'
mutant no_memory_min      $SAMP $TS test_sampler_update_memory_rule 'self.count.clamp(max=self.memory) + new' 'self.count + new'
mutant bins_not_masked    $SAMP $TS $DPROB '* self.valid[layout]' '* torch.ones_like(self.valid[layout])'
# --- added ---
mutant no_per_key_mean    $SAMP $TS $ONE 'returns.flatten()) / visits' 'returns.flatten())'
mutant no_episode_key     $SAMP $TS $ONE '(env * self.horizon + episode)' '(env * self.horizon)'
mutant no_env_key         $SAMP $TS $ONE '(env * self.horizon + episode)' '(episode + 0 * env)'
mutant probs_ignored      $SAMP $TS $DPROB 'p = self.probs[None] *' 'p = torch.ones_like(self.probs)[None] *'
mutant no_route_clamp     $SAMP $TS test_draw_clamps_to_the_route_end 'torch.minimum((bin + u) * BIN_LEN, self.route_len[layout] - 1e-3)' '(bin + u) * BIN_LEN'
mutant timeout_on_success $SAMP $TS $FLAGS 'truncated.to(self.device) & ~success' 'truncated.to(self.device)'
mutant no_bin_clamp       $SAMP $TS $FLAGS 'bin.to(self.device).clamp(0, self.n_bins - 1)' 'bin.to(self.device)'
mutant pos_all_rows       $SIM $TH $FIELDS 'torch.where(m[:, None], pos, self.rigid.pos)' 'pos'
mutant goal_all_rows      $SIM $TH $FIELDS 'torch.where(m, leg, self.goal_index)' 'leg'
mutant arc_all_rows       $SIM $TH $FIELDS 'torch.where(m, arc, self.tracker_arc)' 'arc'
mutant override_unused    $SIM $TH $USES 'self.reset_rows(done, draw, start_override=override)' 'self.reset_rows(done, draw)'
mutant no_gamma           $SAMP $TS $RLIT 'self.ring_reward[:, t] + self.gamma * next_return' 'self.ring_reward[:, t] + next_return'
mutant timeout_uses_mean  $SAMP $TS $TOUT 'torch.where(self.ring_clip_end, self.value.mean()' 'torch.where(self.ring_clip_end | self.ring_timed_out, self.value.mean()'
mutant timeout_not_done   $SAMP $TS $TOUT 'done = self.ring_terminated | self.ring_clip_end | self.ring_timed_out' 'done = self.ring_terminated | self.ring_clip_end'
mutant focus_weight       $SAMP $TS $DLIT '(1.0 - self.explore - self.keep) * focus' '(1.0 - self.explore) * focus'
mutant steepness_sign     $SAMP $TS $DLIT 'torch.softmax(-self.steepness' 'torch.softmax(self.steepness'
mutant value_init_zero    $SAMP $TS test_sampler_initial_state 'torch.full((self.n_bins,), self.v_max, **kw)' 'torch.zeros(self.n_bins, **kw)'
mutant bin_len            $SAMP $TS test_bin_len 'BIN_LEN = 0.8 ' 'BIN_LEN = 1.0 '
mutant ratio_default      $RATIO $TR test_ratio_value '/ 8 * 16' '/ 8 * 8'
mutant ratio_rounds       $RATIO $TR $FIRE 'int((step - self.prev) * self.ratio)' 'round((step - self.prev) * self.ratio)'
mutant ratio_prev_not_loaded $RATIO $TR test_ratio_state_roundtrip '        self.prev = d["prev"]
' ''
mutant generator_not_loaded $SAMP $TS $RT '        self.generator.set_state(d["generator"].clone())
' ''
mutant position_not_loaded $SAMP $TS $RT 'self.position = int(d["position"])' 'pass'
restore
echo "restored: $(PT $TR $TS $TH | grep -oE '[0-9]+ passed')"
exit $fail
