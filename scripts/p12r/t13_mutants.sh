# T13 mutant battery (Claude only). Each mutant must turn tests/test_gpusim_gate.py red; an EXIT trap restores.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
set +e
G=dreamnav/gpusim/gate.py
cp $G /tmp/t13g.bak; trap "cp /tmp/t13g.bak $G" EXIT
mut() {  # mut <name> <file> <old> <new>: exact single replacement, then run the tests and restore
  $PY - "$2" "$3" "$4" <<'PY' || { echo "$1: NOT APPLIED"; return; }
import sys
f, old, new = sys.argv[1:]
s = open(f).read()
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
PY
  r=$($PY -m pytest -q -p no:warnings tests/test_gpusim_gate.py 2>&1 | tail -1); echo "$1: $r"
  cp /tmp/t13g.bak $G
}
# plan mutants: (a) E4 agreement over only the non-contact samples; (b) E6 gp compared with > in place of <=;
# (c) the E3 tangency check skipped
mut a $G "    agree = float((rep_flag == bullet_flag).mean())" "    agree = float((rep_flag == bullet_flag)[~bullet_flag].mean())"
mut b $G "f\"{name}.gp\": dgp <= T[\"gp\"]," "f\"{name}.gp\": dgp > T[\"gp\"],"
mut c $G "\"nontangent\": metrics[\"nontangent\"] == 0," "\"nontangent\": True,"
mut c2 $G "            tangent.append(value <= limit)" "            tangent.append(True)"
# extra: graze limit for both kinds; miss limit for both kinds; collision_iter without the -1; e5h without the None
# guard; Newcombe lower bound with the wrong Wilson half; E5 pos error against the pre-step pos; shim channels swapped
mut d $G "            limit = tiers[\"tangent_miss\"] if kind == \"short\" else tiers[\"tangent_graze\"]" "            limit = tiers[\"tangent_miss\"]"
mut e $G "            limit = tiers[\"tangent_miss\"] if kind == \"short\" else tiers[\"tangent_graze\"]" "            limit = tiers[\"tangent_graze\"]"
mut f $G "    expected = np.where(np.asarray(collision, dtype=bool), np.asarray(aviary_steps) - 1, -1)" "    expected = np.where(np.asarray(collision, dtype=bool), np.asarray(aviary_steps), -1)"
mut g $G "    if bound is None:" "    if bound is None and False:"
mut h $G "    return float(d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2))," "    return float(d - np.sqrt((p1 - l1) ** 2 + (p2 - l2) ** 2)),"
mut i $G "    metrics = {\"free.pos\": _amax(rep[\"pos\"][:nf] - np.asarray(log[\"next_pos\"][free], dtype=np.float64))," "    metrics = {\"free.pos\": _amax(rep[\"pos\"][:nf] - np.asarray(log[\"pos\"][free], dtype=np.float64)),"
mut j $G "        return _np(torch.cat([r.pos[i], r.quat[i], rpy, r.vel[i], r.ang_vel[i]]))" "        return _np(torch.cat([r.pos[i], r.quat[i], r.vel[i], rpy, r.ang_vel[i]]))"
mut k $G "    agree = int(sum(x[\"outcome\"] == y[\"outcome\"] for x, y in zip(b, g)))" "    agree = int(sum(x[\"outcome\"] == \"success\" for x, y in zip(b, g)))"
mut l $G "    if shutil.which(\"nvidia-smi\") is not None:" "    if True:"
cmp $G /tmp/t13g.bak && echo restored
