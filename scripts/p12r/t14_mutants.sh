# T14 mutant battery (Claude only). Each mutant must turn tests/test_gpusim_sb3_adapter.py red; an EXIT trap restores.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
set +e
A=dreamnav/gpusim/sb3_adapter.py
cp $A /tmp/t14a.bak; trap "cp /tmp/t14a.bak $A" EXIT
mut() {  # mut <name> <old> <new>: exact single replacement, then run the tests and restore
  $PY - "$A" "$2" "$3" <<'PY' || { echo "$1: NOT APPLIED"; return; }
import sys
f, old, new = sys.argv[1:]
s = open(f).read()
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
PY
  r=$($PY -m pytest -q -p no:warnings tests/test_gpusim_sb3_adapter.py 2>&1 | tail -1); echo "$1: $r"
  cp /tmp/t14a.bak $A
}
# plan mutants: (a) terminal_observation = post-reset obs; (b) truncated rows not flagged
mut a '                row["terminal_observation"] = terminal[i].copy()' '                row["terminal_observation"] = out[i].copy()'
mut b '            row = {"TimeLimit.truncated": bool(truncated[i] and not terminated[i])}' '            row = {"TimeLimit.truncated": False}'
mut c '        dones = terminated | truncated' '        dones = terminated'
mut d '            row = {"TimeLimit.truncated": bool(truncated[i] and not terminated[i])}' '            row = {"TimeLimit.truncated": bool(dones[i])}'
mut e '            out, terminal = policy_obs, info["terminal_policy_obs"]' '            out, terminal = policy_obs, info["terminal_obs"]'
mut f '        out = policy_obs if self.use_policy_obs else obs' '        out = obs'
mut g '        self.sim.generator.manual_seed(int(seed))' '        int(seed)'
mut h '        if attr_name == "render_mode":' '        if attr_name == "render_modes":'
mut i '        rewards = reward.detach().cpu().numpy().astype(np.float32)' '        rewards = reward.detach().cpu().numpy()'
mut j '        self.sim.set_state(state)' '        return None'
mut k '            if dones[i]:' '            if terminated[i]:'
mut l '            return [None] * self.sim.n' '            return [None]'
mut m '        raise NotImplementedError(f"GpuSimVecEnv.env_method({method_name!r})")' '        return []'
cmp $A /tmp/t14a.bak && echo restored
