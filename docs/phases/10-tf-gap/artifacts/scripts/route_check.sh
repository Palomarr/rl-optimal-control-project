# T7: DRY=1 routing of every name in t8_names.txt and t9_names.txt against a literal table; known-bad names exit 8.
S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10'
fail=0; n=0
declare -A EXP
while IFS='=' read -r name expected; do EXP[$name]=$expected; done <<'TABLE'
ens-a-E1=runs/phase06/world/tf-small/seed0/world-cal.pt runs/phase06/world/tf-small/seed1/world-cal.pt runs/phase06/world/tf-small/seed2/world-cal.pt | mpc+subgoal 370000 75 runs/phase10/screen/ens-a-E1 --ensemble-config runs/phase10/ens/E-a/ensemble.json
tf-small-seed6-SCR=runs/phase10/world/tf-small/seed6/world-cal.pt | mpc+subgoal 370000 75 runs/phase10/screen/tf-small-seed6-SCR 
tf-small-seed7-SCR=runs/phase10/world/tf-small/seed7/world-cal.pt | mpc+subgoal 370000 75 runs/phase10/screen/tf-small-seed7-SCR 
tf-small-seed8-SCR=runs/phase10/world/tf-small/seed8/world-cal.pt | mpc+subgoal 370000 75 runs/phase10/screen/tf-small-seed8-SCR 
tf-small-seed9-SCR=runs/phase10/world/tf-small/seed9/world-cal.pt | mpc+subgoal 370000 75 runs/phase10/screen/tf-small-seed9-SCR 
tf-small-seed10-SCR=runs/phase10/world/tf-small/seed10/world-cal.pt | mpc+subgoal 370000 75 runs/phase10/screen/tf-small-seed10-SCR 
tf-small-seed11-SCR=runs/phase10/world/tf-small/seed11/world-cal.pt | mpc+subgoal 370000 75 runs/phase10/screen/tf-small-seed11-SCR 
ens-a-B=runs/phase06/world/tf-small/seed0/world-cal.pt runs/phase06/world/tf-small/seed1/world-cal.pt runs/phase06/world/tf-small/seed2/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/ens-a-B --ensemble-config runs/phase10/ens/E-a/ensemble.json
ens-c-B=runs/phase10/world/tf-small/seed6/world-cal.pt runs/phase10/world/tf-small/seed7/world-cal.pt runs/phase10/world/tf-small/seed8/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/ens-c-B --ensemble-config runs/phase10/ens/E-c/ensemble.json
ens-b-B=runs/phase08/world/tf-small/seed3/world-cal.pt runs/phase08/world/tf-small/seed4/world-cal.pt runs/phase08/world/tf-small/seed5/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/ens-b-B --ensemble-config runs/phase10/ens/E-b/ensemble.json
gru-B-seed0=runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/gru-B-seed0 
gru-B-seed1=runs/world-v2-matrix/mixed+mpc-lead5/seed1/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/gru-B-seed1 
gru-B-seed2=runs/world-v2-matrix/mixed+mpc-lead5/seed2/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/gru-B-seed2 
tf-small-seed0-B=runs/phase06/world/tf-small/seed0/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed0-B 
tf-small-seed1-B=runs/phase06/world/tf-small/seed1/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed1-B 
tf-small-seed2-B=runs/phase06/world/tf-small/seed2/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed2-B 
tf-small-seed3-B=runs/phase08/world/tf-small/seed3/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed3-B 
tf-small-seed4-B=runs/phase08/world/tf-small/seed4/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed4-B 
tf-small-seed5-B=runs/phase08/world/tf-small/seed5/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed5-B 
tf-small-seed6-B=runs/phase10/world/tf-small/seed6/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed6-B 
tf-small-seed7-B=runs/phase10/world/tf-small/seed7/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed7-B 
tf-small-seed8-B=runs/phase10/world/tf-small/seed8/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed8-B 
tf-small-seed9-B=runs/phase10/world/tf-small/seed9/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed9-B 
tf-small-seed10-B=runs/phase10/world/tf-small/seed10/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed10-B 
tf-small-seed11-B=runs/phase10/world/tf-small/seed11/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/tf-small-seed11-B 
gru-ens-B=runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt runs/world-v2-matrix/mixed+mpc-lead5/seed1/world-cal.pt runs/world-v2-matrix/mixed+mpc-lead5/seed2/world-cal.pt | mpc+subgoal 400000 150 runs/phase10/gru-ens-B --ensemble-config runs/phase10/ens/G-E/ensemble.json
TABLE
for name in $(cat "$S/t8_names.txt" "$S/t9_names.txt"); do
  n=$((n + 1)); got=$(DRY=1 bash "$S/fly.sh" $name)
  [ -n "${EXP[$name]+x}" ] || { echo "NO EXPECTED ROW for $name"; fail=1; continue; }
  [ "$got" = "${EXP[$name]}" ] || { echo "MISMATCH $name: got '$got' expected '${EXP[$name]}'"; fail=1; }
done
[ $n = 26 ] && [ ${#EXP[@]} = 26 ] || { echo "count: $n names, ${#EXP[@]} table rows (expected 26)"; fail=1; }
for bad in tf-small-seed12-B ens-d-B tf-small-seed5-SCR gru-B-seed3; do
  DRY=1 bash "$S/fly.sh" $bad >/dev/null; rc=$?; [ $rc = 8 ] || { echo "known-bad $bad rc=$rc"; fail=1; }
done
echo "smoke override: $(SMOKE=1 DRY=1 bash "$S/fly.sh" ens-a-B)"
[ $fail = 0 ] && echo "ROUTING OK ($n names, 4 known-bad exit 8)"
exit $fail
