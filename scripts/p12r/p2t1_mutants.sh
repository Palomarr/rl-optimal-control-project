#!/usr/bin/env bash
# Phase 12r Part 2 T1 mutants (Claude). Each mutant must turn its named test red. Run from Git Bash.
# The module is restored from a copy kept outside the repo (never git checkout over the working file).
cd "C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 2
F=dreamnav/supermimic/normalization.py; KEEP=$(mktemp); cp "$F" "$KEEP"; trap 'cp "$KEEP" "$F"; rm -f "$KEEP"' EXIT
PT() { MSYS_NO_PATHCONV=1 wsl -e bash -lc "bash '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/pytest.sh' tests/test_sm_normalization.py" 2>&1; }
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
  if echo "$out" | grep -q "FAILED tests/test_sm_normalization.py::$2"; then echo "killed   $1 -> $2 ($(echo "$out" | grep -oE '[0-9]+ failed'))"
  else echo "SURVIVED $1 (expected $2 red)"; fail=1; fi
}
mutant eps_1e-8        test_norm_initial_forward               'eps: float = 1e-2' 'eps: float = 1e-8'
mutant old_mean_in_var test_norm_matches_literal_two_batches   'delta * (bm - self.mean))' 'delta * delta)'
mutant unbiased_true   test_norm_matches_literal_two_batches   'unbiased=False' 'unbiased=True'
mutant sqrt_var_eps    test_norm_initial_forward               '(torch.sqrt(self.var) + self.eps)' 'torch.sqrt(self.var + self.eps)'
mutant no_train_gate   test_norm_update_is_noop_in_eval        'if not self.training:' 'if False:'
cp "$KEEP" "$F"
out=$(PT); echo "restored: $(echo "$out" | grep -oE '[0-9]+ passed')"
exit $fail
