#!/usr/bin/env bash
# Phase 12r Part 2 T4 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# The module is restored from a copy kept outside the repo (never git checkout over the working file).
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
F=dreamnav/supermimic/replay.py; KEEP=$(mktemp); cp "$F" "$KEEP"; trap 'cp "$KEEP" "$F"; rm -f "$KEEP"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' tests/test_sm_replay.py" 2>&1; }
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
  if echo "$out" | grep -q "FAILED tests/test_sm_replay.py::$2"; then echo "killed   $1 -> $2 ($(echo "$out" | grep -oE '[0-9]+ failed'))"
  else echo "SURVIVED $1 (expected $2 red)"; fail=1; fi
}
mutant valid_to_last    test_sample_window_validity                       'count[:, L - 1:L - 1 + starts]' 'count[:, L:L + starts]'
mutant ignore_dones     test_sample_window_validity                       '- count[:, :starts]) == 0 ' '- count[:, :starts]) >= 0 '
mutant uniform_pairs    test_env_then_start_distribution                  'env = torch.multinomial(env_ok.double(), int(batch), replacement=True, generator=g)
        start = torch.multinomial(valid[env].double(), 1, generator=g).squeeze(1)' 'flat = torch.multinomial(valid.double().flatten(), int(batch), replacement=True, generator=g)
        env, start = flat // starts, flat % starts'
mutant clamp_action     test_replay_stores_raw_action                     'row[k].detach().to(device=self.device, dtype=dt)' '(row[k].clamp(-1, 1) if k == "action" else row[k]).detach().to(device=self.device, dtype=dt)'
mutant gen_not_saved    test_state_dict_roundtrip_same_draws              'self.generator.set_state(d["generator"].clone())' 'pass  # mutant'
mutant pad_strict       test_sample_causal_pads_before_done               'lo = before[env, end] + 1' 'lo = before[env, end]'
mutant own_generator    test_sample_with_other_generator_leaves_own_state 'g = self.generator if generator is None else generator' 'g = self.generator'
cp "$KEEP" "$F"
out=$(PT); echo "restored: $(echo "$out" | grep -oE '[0-9]+ passed')"
exit $fail
