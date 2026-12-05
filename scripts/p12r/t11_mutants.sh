# T11 mutant battery (Claude only). Each mutant must turn tests/test_gpusim_sim.py red; an EXIT trap restores.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
set +e
D=dreamnav/gpusim/sim.py
cp $D /tmp/t11s.bak; trap "cp /tmp/t11s.bak $D" EXIT
mut() {  # mut <name> <old> <new>: exact single replacement, then run the tests and restore
  $PY - "$D" "$2" "$3" <<'PY' || { echo "$1: NOT APPLIED"; return; }
import sys
f, old, new = sys.argv[1:]
s = open(f).read()
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
PY
  r=$($PY -m pytest -q -p no:warnings tests/test_gpusim_sim.py 2>&1 | tail -1); echo "$1: $r"; cp /tmp/t11s.bak $D
}
mut a "            rigid = new.where(active, rigid)" "            rigid = new"
mut a2 "touch = contact(pose3.pos, pose3.quat," "touch = contact(pos, new.quat,"
mut a3 "smooth = ((a32 - self.previous_action) ** 2).sum(-1).to(torch.float64)" "smooth = ((action.to(torch.float64) - self.previous_action.to(torch.float64)) ** 2).sum(-1)"
mut b "            yt = torch.remainder(yt + math.pi, 2 * math.pi) - math.pi" "            yt = yt"
mut c "reached = (distance_after < cfg.goal_radius) & ~collided" "reached = distance_after < cfg.goal_radius"
mut d "smooth = ((a32 - self.previous_action)" "smooth = ((action.to(torch.float32) - self.previous_action)"
mut e "            self.tracker_leg = torch.where(m, torch.full_like(self.tracker_leg, -1), self.tracker_leg)
            self.tracker_arc = torch.where(m, torch.zeros_like(self.tracker_arc), self.tracker_arc)" "            pass"
mut f "        self.generator.set_state(d[\"generator\"].clone())" "        pass"
mut g "physics_step(new, rpm, self.conventions, force_quat=fq)" "physics_step(new, rpm, self.conventions)"
mut h "s[\"force_quat\"] if \"force_quat\" in s else s[\"quat\"]" "s[\"quat\"]"
cmp $D /tmp/t11s.bak && echo restored
