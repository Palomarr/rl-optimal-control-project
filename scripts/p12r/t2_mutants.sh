# T2 mutant battery (Claude only). Each mutant must turn tests/test_gpusim_oracle.py red; the tree is restored by git stash-free copy.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
C=dreamnav/gpusim/constants.py; O=dreamnav/gpusim/oracle.py
set +e; cp $C /tmp/t2c.bak; cp $O /tmp/t2o.bak; trap "cp /tmp/t2c.bak $C; cp /tmp/t2o.bak $O" EXIT
run() { r=$($PY -m pytest -q tests/test_gpusim_oracle.py 2>&1 | tail -1); echo "$1: $r"; cp /tmp/t2c.bak $C; cp /tmp/t2o.bak $O; }
sed -i 's/^KF = 3.16e-10$/KF = 3.16e-10 * (1 + 1e-12)/' $C; grep -q "1e-12" $C || echo "a NOT APPLIED"; run a
sed -i 's/^PROP_POS = ((0.028, -0.028, 0.0), (-0.028, -0.028, 0.0),/PROP_POS = ((-0.028, -0.028, 0.0), (0.028, -0.028, 0.0),/' $C; grep -q "^PROP_POS = ((-0.028" $C || echo "b NOT APPLIED"; run b
$PY - <<'PY'
f = "dreamnav/gpusim/oracle.py"; s = open(f).read()
a = "        pos = np.asarray(pos, dtype=np.float64)\n"
s = s.replace(a, a + "        before = (np.array(self.last_rpy), np.array(self.integral_rpy_e), np.array(self.integral_pos_e))\n", 1)
s = s.replace("        return (np.array(rpm, dtype=np.float64), np.array(self.last_rpy, dtype=np.float64),\n"
              "                np.array(self.integral_rpy_e, dtype=np.float64), np.array(self.integral_pos_e, dtype=np.float64))",
              "        return (np.array(rpm, dtype=np.float64),) + before", 1)
assert "+ before" in s; open(f, "w").write(s)
PY
run c
cmp $C /tmp/t2c.bak && cmp $O /tmp/t2o.bak && echo restored
