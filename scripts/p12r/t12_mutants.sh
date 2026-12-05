# T12 mutant battery (Claude only). Each mutant must turn tests/test_gpusim_reference.py red; an EXIT trap restores.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
set +e
R=dreamnav/gpusim/reference.py
T=dreamnav/gpusim/strata.py
cp $R /tmp/t12r.bak; cp $T /tmp/t12t.bak; trap "cp /tmp/t12r.bak $R; cp /tmp/t12t.bak $T" EXIT
mut() {  # mut <name> <file> <old> <new>: exact single replacement, then run the tests and restore
  $PY - "$2" "$3" "$4" <<'PY' || { echo "$1: NOT APPLIED"; return; }
import sys
f, old, new = sys.argv[1:]
s = open(f).read()
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
PY
  r=$($PY -m pytest -q -p no:warnings tests/test_gpusim_reference.py 2>&1 | tail -1); echo "$1: $r"
  cp /tmp/t12r.bak $R; cp /tmp/t12t.bak $T
}
# plan mutants: (a) normalisation without eps; (b) PID wrapper not restored
mut a $R "/ np.sqrt(var + eps), -clip, clip)" "/ np.sqrt(var), -clip, clip)"
mut b $R "        pid.computeControl, aviary.step = inner_control, inner_step" "        aviary.step = inner_step"
mut c $R "        pid.computeControl, aviary.step = inner_control, inner_step" "        pid.computeControl = inner_control"
mut d $R "    s[\"force_quat\"] = link_quat(base)" "    s[\"force_quat\"] = s[\"quat\"].copy()"
mut e $R "return (-1 if tracker.leg is None else int(tracker.leg)), float(tracker.arc)" "return (-1 if tracker.leg is None else int(tracker.leg)), 0.0"
mut f $R "    return obs, policy_obs, reward, terminated, truncated, info, ctrl, len(calls)" "    return obs, policy_obs, reward, terminated, truncated, info, ctrl, 6"
mut g $R "/ np.sqrt(var + eps), -clip, clip)" "/ np.sqrt(var + eps), -np.inf, np.inf)"
mut h $R "    policy_obs = obs if env is base else env.substitute(obs, info)" "    policy_obs = obs"
mut i $R "                    row[\"next_\" + k] = post[k]" "                    row[\"next_\" + k] = pre[k]"
mut j $R "               \"last_rpy\": np.array(pid.last_rpy, dtype=np.float64)," "               \"last_rpy\": np.array(pid.last_rpy, dtype=np.float64) * 0,"
mut k $T "        ok = (np.abs(g - target) <= GAP_TOL) & (g >= NEAR_GAP[0]) & (g <= NEAR_GAP[1]) & room" "        ok = room"
mut l $T "        d = np.column_stack([-cy * nv[:, 0] - sy * nv[:, 1], sy * nv[:, 0] - cy * nv[:, 1], -nv[:, 2]])" "        d = np.column_stack([-cy * nv[:, 0] + sy * nv[:, 1], -sy * nv[:, 0] - cy * nv[:, 1], -nv[:, 2]])"
mut m $T "        ok = (np.abs(g - target) <= GAP_TOL) & (g >= COLLISION_GAP[0]) & (g <= COLLISION_GAP[1]) & bounds" "        ok = bounds"
cmp $R /tmp/t12r.bak && cmp $T /tmp/t12t.bak && echo restored
