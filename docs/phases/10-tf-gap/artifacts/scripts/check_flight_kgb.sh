source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
# T7 check_flight.py known-good / known-bads (exit codes printed; expected: 0 1 1 1).
set +e
T=$TF6/tf-small; A="$T/seed0/world-cal.pt $T/seed1/world-cal.pt $T/seed2/world-cal.pt"; F=~/p10-smoke/t1/ens-a-flight; J=~/p10-smoke/t1/ens-a.json
$PY $S/check_flight.py $F 1950000 5 mpc+subgoal $A --ensemble-config $J; echo "known-good rc=$?"
$PY $S/check_flight.py $F 1950000 5 mpc+subgoal $T/seed1/world-cal.pt $T/seed0/world-cal.pt $T/seed2/world-cal.pt --ensemble-config $J > /dev/null; echo "reordered rc=$?"
$PY $S/check_flight.py $F 1950000 5 mpc+subgoal $T/seed0/world-cal.pt $T/seed1/world-cal.pt --ensemble-config $J > /dev/null; echo "two-path rc=$?"
$PY $S/check_flight.py ~/p10-smoke/t6/seed6 1950000 5 mpc+subgoal $R10/world/tf-small/seed7/world-cal.pt > /dev/null; echo "seed6-vs-seed7 rc=$?"
$PY $S/check_flight.py ~/p10-smoke/t6/seed6 1950000 5 mpc+subgoal $R10/world/tf-small/seed6/world-cal.pt; echo "seed6 own rc=$?"
