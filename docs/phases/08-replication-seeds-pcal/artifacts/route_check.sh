# T8 step 2: DRY=1 routing of all 33 names against a literal table; known-bad names must exit 8.
S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08'
fail=0
while read -r name expected; do
  got=$(DRY=1 bash "$S/fly.sh" $name)
  [ "$got" = "$expected" ] || { echo "MISMATCH $name: got '$got' expected '$expected'"; fail=1; }
done <<'TABLE'
gru-A-seed0 runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt mpc 380000 150 runs/phase08/gru-A-seed0
gru-A-seed1 runs/world-v2-matrix/mixed+mpc-lead5/seed1/world-cal.pt mpc 380000 150 runs/phase08/gru-A-seed1
gru-A-seed2 runs/world-v2-matrix/mixed+mpc-lead5/seed2/world-cal.pt mpc 380000 150 runs/phase08/gru-A-seed2
gru-B-seed0 runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt mpc+subgoal 380000 150 runs/phase08/gru-B-seed0
gru-B-seed1 runs/world-v2-matrix/mixed+mpc-lead5/seed1/world-cal.pt mpc+subgoal 380000 150 runs/phase08/gru-B-seed1
gru-B-seed2 runs/world-v2-matrix/mixed+mpc-lead5/seed2/world-cal.pt mpc+subgoal 380000 150 runs/phase08/gru-B-seed2
gru-C-seed0 runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt mpc+veto 380000 150 runs/phase08/gru-C-seed0
gru-C-seed1 runs/world-v2-matrix/mixed+mpc-lead5/seed1/world-cal.pt mpc+veto 380000 150 runs/phase08/gru-C-seed1
gru-C-seed2 runs/world-v2-matrix/mixed+mpc-lead5/seed2/world-cal.pt mpc+veto 380000 150 runs/phase08/gru-C-seed2
tf-small-seed0-B runs/phase06/world/tf-small/seed0/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-seed0-B
tf-small-r22-seed0-B runs/phase07/world/tf-small-r22/seed0/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-r22-seed0-B
tf-small-pcal-seed0-B runs/phase07/world/tf-small-pcal/seed0/world-pcal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-pcal-seed0-B
tf-small-seed1-B runs/phase06/world/tf-small/seed1/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-seed1-B
tf-small-r22-seed1-B runs/phase07/world/tf-small-r22/seed1/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-r22-seed1-B
tf-small-pcal-seed1-B runs/phase07/world/tf-small-pcal/seed1/world-pcal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-pcal-seed1-B
tf-small-seed2-B runs/phase06/world/tf-small/seed2/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-seed2-B
tf-small-r22-seed2-B runs/phase07/world/tf-small-r22/seed2/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-r22-seed2-B
tf-small-pcal-seed2-B runs/phase07/world/tf-small-pcal/seed2/world-pcal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-pcal-seed2-B
tf-small-seed3-B runs/phase08/world/tf-small/seed3/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-seed3-B
tf-small-r22-seed3-B runs/phase08/world/tf-small-r22/seed3/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-r22-seed3-B
tf-small-pcal-seed3-B runs/phase08/world/tf-small-pcal/seed3/world-pcal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-pcal-seed3-B
tf-small-seed4-B runs/phase08/world/tf-small/seed4/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-seed4-B
tf-small-r22-seed4-B runs/phase08/world/tf-small-r22/seed4/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-r22-seed4-B
tf-small-pcal-seed4-B runs/phase08/world/tf-small-pcal/seed4/world-pcal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-pcal-seed4-B
tf-small-seed5-B runs/phase08/world/tf-small/seed5/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-seed5-B
tf-small-r22-seed5-B runs/phase08/world/tf-small-r22/seed5/world-cal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-r22-seed5-B
tf-small-pcal-seed5-B runs/phase08/world/tf-small-pcal/seed5/world-pcal.pt mpc+subgoal 380000 150 runs/phase08/tf-small-pcal-seed5-B
pcal-nofb-seed0-M runs/phase08/stage-m/pcal-nofb/seed0/world.pt mpc+subgoal 370000 75 runs/phase08/stage-m/pcal-nofb-seed0-M
pcal-nofb-seed1-M runs/phase08/stage-m/pcal-nofb/seed1/world.pt mpc+subgoal 370000 75 runs/phase08/stage-m/pcal-nofb-seed1-M
pcal-nofb-seed2-M runs/phase08/stage-m/pcal-nofb/seed2/world.pt mpc+subgoal 370000 75 runs/phase08/stage-m/pcal-nofb-seed2-M
tf-small-nofb-seed0-M runs/phase08/stage-m/tf-small-nofb/seed0/world.pt mpc+subgoal 370000 75 runs/phase08/stage-m/tf-small-nofb-seed0-M
tf-small-nofb-seed1-M runs/phase08/stage-m/tf-small-nofb/seed1/world.pt mpc+subgoal 370000 75 runs/phase08/stage-m/tf-small-nofb-seed1-M
tf-small-nofb-seed2-M runs/phase08/stage-m/tf-small-nofb/seed2/world.pt mpc+subgoal 370000 75 runs/phase08/stage-m/tf-small-nofb-seed2-M
TABLE
for bad in tf-small-seed6-B gru-D-seed0 gru-B-seed3; do
  DRY=1 bash "$S/fly.sh" $bad >/dev/null; rc=$?; [ $rc = 8 ] || { echo "known-bad $bad rc=$rc"; fail=1; }
done
echo "smoke override: $(SMOKE=1 DRY=1 bash "$S/fly.sh" tf-small-pcal-seed3-B)"
[ $fail = 0 ] && echo "ROUTING OK (33 names, 3 known-bad exit 8)"
