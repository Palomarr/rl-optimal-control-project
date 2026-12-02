# T7: DRY=1 routing of every phase 09 name against a literal table; known-bad names must exit 8; pcalw-B exits 10 until W0 freezes WSEL.
S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09'
fail=0; n=0
while read -r name expected; do
  got=$(DRY=1 bash "$S/fly.sh" $name)
  n=$((n + 1))
  [ "$got" = "$expected" ] || { echo "MISMATCH $name: got '$got' expected '$expected'"; fail=1; }
done <<'TABLE'
gru-B-seed0 runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt mpc+subgoal 390000 150 runs/phase09/gru-B-seed0 -
gru-B-seed1 runs/world-v2-matrix/mixed+mpc-lead5/seed1/world-cal.pt mpc+subgoal 390000 150 runs/phase09/gru-B-seed1 -
gru-B-seed2 runs/world-v2-matrix/mixed+mpc-lead5/seed2/world-cal.pt mpc+subgoal 390000 150 runs/phase09/gru-B-seed2 -
tf-small-seed0-B runs/phase06/world/tf-small/seed0/world-cal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-seed0-B -
tf-small-seed1-B runs/phase06/world/tf-small/seed1/world-cal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-seed1-B -
tf-small-seed2-B runs/phase06/world/tf-small/seed2/world-cal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-seed2-B -
tf-small-seed3-B runs/phase08/world/tf-small/seed3/world-cal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-seed3-B -
tf-small-seed4-B runs/phase08/world/tf-small/seed4/world-cal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-seed4-B -
tf-small-seed5-B runs/phase08/world/tf-small/seed5/world-cal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-seed5-B -
tf-small-pcal-seed0-B runs/phase07/world/tf-small-pcal/seed0/world-pcal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcal-seed0-B -
tf-small-pcal-seed1-B runs/phase07/world/tf-small-pcal/seed1/world-pcal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcal-seed1-B -
tf-small-pcal-seed2-B runs/phase07/world/tf-small-pcal/seed2/world-pcal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcal-seed2-B -
tf-small-pcal-seed3-B runs/phase08/world/tf-small-pcal/seed3/world-pcal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcal-seed3-B -
tf-small-pcal-seed4-B runs/phase08/world/tf-small-pcal/seed4/world-pcal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcal-seed4-B -
tf-small-pcal-seed5-B runs/phase08/world/tf-small-pcal/seed5/world-pcal.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcal-seed5-B -
tf-small-pcalr-seed0-B runs/phase09/world/tf-small-pcalr/seed0/world-pcalr.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcalr-seed0-B -
tf-small-pcalr-seed1-B runs/phase09/world/tf-small-pcalr/seed1/world-pcalr.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcalr-seed1-B -
tf-small-pcalr-seed2-B runs/phase09/world/tf-small-pcalr/seed2/world-pcalr.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcalr-seed2-B -
tf-small-pcalr-seed3-B runs/phase09/world/tf-small-pcalr/seed3/world-pcalr.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcalr-seed3-B -
tf-small-pcalr-seed4-B runs/phase09/world/tf-small-pcalr/seed4/world-pcalr.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcalr-seed4-B -
tf-small-pcalr-seed5-B runs/phase09/world/tf-small-pcalr/seed5/world-pcalr.pt mpc+subgoal 390000 150 runs/phase09/tf-small-pcalr-seed5-B -
tf-small-pcalw10-seed0-W0 runs/phase07/world/tf-small-pcal/seed0/world-pcal.pt mpc+subgoal 370000 75 runs/phase09/w0/tf-small-pcalw10-seed0-W0 10
tf-small-pcalw10-seed1-W0 runs/phase07/world/tf-small-pcal/seed1/world-pcal.pt mpc+subgoal 370000 75 runs/phase09/w0/tf-small-pcalw10-seed1-W0 10
tf-small-pcalw10-seed2-W0 runs/phase07/world/tf-small-pcal/seed2/world-pcal.pt mpc+subgoal 370000 75 runs/phase09/w0/tf-small-pcalw10-seed2-W0 10
tf-small-pcalw5-seed0-W0 runs/phase07/world/tf-small-pcal/seed0/world-pcal.pt mpc+subgoal 370000 75 runs/phase09/w0/tf-small-pcalw5-seed0-W0 5
tf-small-pcalw5-seed1-W0 runs/phase07/world/tf-small-pcal/seed1/world-pcal.pt mpc+subgoal 370000 75 runs/phase09/w0/tf-small-pcalw5-seed1-W0 5
tf-small-pcalw5-seed2-W0 runs/phase07/world/tf-small-pcal/seed2/world-pcal.pt mpc+subgoal 370000 75 runs/phase09/w0/tf-small-pcalw5-seed2-W0 5
tf-small-pcalw2.5-seed0-W0 runs/phase07/world/tf-small-pcal/seed0/world-pcal.pt mpc+subgoal 370000 75 runs/phase09/w0/tf-small-pcalw2.5-seed0-W0 2.5
tf-small-pcalw2.5-seed1-W0 runs/phase07/world/tf-small-pcal/seed1/world-pcal.pt mpc+subgoal 370000 75 runs/phase09/w0/tf-small-pcalw2.5-seed1-W0 2.5
tf-small-pcalw2.5-seed2-W0 runs/phase07/world/tf-small-pcal/seed2/world-pcal.pt mpc+subgoal 370000 75 runs/phase09/w0/tf-small-pcalw2.5-seed2-W0 2.5
TABLE
for bad in tf-small-pcalw7-seed0-W0 tf-small-pcalr-seed6-B gru-A-seed0; do
  DRY=1 bash "$S/fly.sh" $bad >/dev/null; rc=$?; [ $rc = 8 ] || { echo "known-bad $bad rc=$rc"; fail=1; }
done
DRY=1 bash "$S/fly.sh" tf-small-pcalw-seed0-B >/dev/null; rc=$?; echo "tf-small-pcalw-seed0-B (WSEL unset) rc=$rc"
echo "smoke override: $(SMOKE=1 DRY=1 bash "$S/fly.sh" tf-small-pcalw5-seed0-W0)"
[ $fail = 0 ] && echo "ROUTING OK ($n names, 3 known-bad exit 8)"
