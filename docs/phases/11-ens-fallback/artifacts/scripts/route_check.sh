source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T5: DRY=1 routing of the 15 non-KSEL names against a literal table (the 3 KSEL names must refuse with 4 while
# ksel.py has no frozen K; once it prints K they must route as the AND row + --valid-quorum K);
# ens-a-K3 and other unknown names must exit 8.
set +e
fail=0; n=0
declare -A EXP
while IFS='=' read -r name expected; do EXP[$name]=$expected; done <<'TABLE'
ens-a-D0=runs/phase06/world/tf-small/seed0/world-cal.pt runs/phase06/world/tf-small/seed1/world-cal.pt runs/phase06/world/tf-small/seed2/world-cal.pt | mpc+subgoal 400000 150 runs/phase11/d0/ens-a-D0 --ensemble-config runs/phase10/ens/E-a/ensemble.json --validity-stats
ens-c-D0=runs/phase10/world/tf-small/seed6/world-cal.pt runs/phase10/world/tf-small/seed7/world-cal.pt runs/phase10/world/tf-small/seed8/world-cal.pt | mpc+subgoal 400000 150 runs/phase11/d0/ens-c-D0 --ensemble-config runs/phase10/ens/E-c/ensemble.json --validity-stats
gru-ens-D0=runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt runs/world-v2-matrix/mixed+mpc-lead5/seed1/world-cal.pt runs/world-v2-matrix/mixed+mpc-lead5/seed2/world-cal.pt | mpc+subgoal 400000 150 runs/phase11/d0/gru-ens-D0 --ensemble-config runs/phase10/ens/G-E/ensemble.json --validity-stats
ens-a-FB=runs/phase06/world/tf-small/seed0/world-cal.pt runs/phase06/world/tf-small/seed1/world-cal.pt runs/phase06/world/tf-small/seed2/world-cal.pt | mpc+subgoal 400000 150 runs/phase11/k0/ens-a-FB --ensemble-config runs/phase10/ens/E-a/ensemble.json --fallback-action best-mean
ens-c-FB=runs/phase10/world/tf-small/seed6/world-cal.pt runs/phase10/world/tf-small/seed7/world-cal.pt runs/phase10/world/tf-small/seed8/world-cal.pt | mpc+subgoal 400000 150 runs/phase11/k0/ens-c-FB --ensemble-config runs/phase10/ens/E-c/ensemble.json --fallback-action best-mean
ens-a-K2=runs/phase06/world/tf-small/seed0/world-cal.pt runs/phase06/world/tf-small/seed1/world-cal.pt runs/phase06/world/tf-small/seed2/world-cal.pt | mpc+subgoal 400000 150 runs/phase11/k0/ens-a-K2 --ensemble-config runs/phase10/ens/E-a/ensemble.json --valid-quorum 2
ens-a-K1=runs/phase06/world/tf-small/seed0/world-cal.pt runs/phase06/world/tf-small/seed1/world-cal.pt runs/phase06/world/tf-small/seed2/world-cal.pt | mpc+subgoal 400000 150 runs/phase11/k0/ens-a-K1 --ensemble-config runs/phase10/ens/E-a/ensemble.json --valid-quorum 1
ens-c-K2=runs/phase10/world/tf-small/seed6/world-cal.pt runs/phase10/world/tf-small/seed7/world-cal.pt runs/phase10/world/tf-small/seed8/world-cal.pt | mpc+subgoal 400000 150 runs/phase11/k0/ens-c-K2 --ensemble-config runs/phase10/ens/E-c/ensemble.json --valid-quorum 2
ens-c-K1=runs/phase10/world/tf-small/seed6/world-cal.pt runs/phase10/world/tf-small/seed7/world-cal.pt runs/phase10/world/tf-small/seed8/world-cal.pt | mpc+subgoal 400000 150 runs/phase11/k0/ens-c-K1 --ensemble-config runs/phase10/ens/E-c/ensemble.json --valid-quorum 1
gru-B-seed0=runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt | mpc+subgoal 410000 150 runs/phase11/gru-B-seed0 
gru-B-seed1=runs/world-v2-matrix/mixed+mpc-lead5/seed1/world-cal.pt | mpc+subgoal 410000 150 runs/phase11/gru-B-seed1 
gru-B-seed2=runs/world-v2-matrix/mixed+mpc-lead5/seed2/world-cal.pt | mpc+subgoal 410000 150 runs/phase11/gru-B-seed2 
ens-a-AND=runs/phase06/world/tf-small/seed0/world-cal.pt runs/phase06/world/tf-small/seed1/world-cal.pt runs/phase06/world/tf-small/seed2/world-cal.pt | mpc+subgoal 410000 150 runs/phase11/ens-a-AND --ensemble-config runs/phase10/ens/E-a/ensemble.json
ens-c-AND=runs/phase10/world/tf-small/seed6/world-cal.pt runs/phase10/world/tf-small/seed7/world-cal.pt runs/phase10/world/tf-small/seed8/world-cal.pt | mpc+subgoal 410000 150 runs/phase11/ens-c-AND --ensemble-config runs/phase10/ens/E-c/ensemble.json
gru-ens-AND=runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt runs/world-v2-matrix/mixed+mpc-lead5/seed1/world-cal.pt runs/world-v2-matrix/mixed+mpc-lead5/seed2/world-cal.pt | mpc+subgoal 410000 150 runs/phase11/gru-ens-AND --ensemble-config runs/phase10/ens/G-E/ensemble.json
TABLE
for name in "${!EXP[@]}"; do
  n=$((n + 1)); got=$(DRY=1 bash "$S/fly.sh" $name); rc=$?
  [ $rc = 0 ] && [ "$got" = "${EXP[$name]}" ] || { echo "MISMATCH $name rc=$rc: got '$got' expected '${EXP[$name]}'"; fail=1; }
done
[ $n = 15 ] || { echo "count: $n table rows (expected 15)"; fail=1; }
if K=$($PY "$S/ksel.py" 2>/dev/null); then   # after T9: KSEL row = AND row (name swapped) + --valid-quorum K
  for b in ens-a ens-c gru-ens; do
    want="$(echo "${EXP[$b-AND]}" | sed "s#/$b-AND #/$b-KSEL #") --valid-quorum $K"
    got=$(DRY=1 bash "$S/fly.sh" $b-KSEL); [ "$got" = "$want" ] || { echo "MISMATCH $b-KSEL: got '$got' expected '$want'"; fail=1; }
  done; echo "KSEL routed with K=$K"
else
  for name in ens-a-KSEL ens-c-KSEL gru-ens-KSEL; do
    DRY=1 bash "$S/fly.sh" $name > /dev/null 2>&1; rc=$?; [ $rc = 4 ] || { echo "KSEL without ksel.json $name rc=$rc (want 4)"; fail=1; }
  done
fi
for bad in ens-a-K3 ens-a-K0 gru-ens-FB gru-ens-K2 ens-b-AND gru-B-seed3 ens-a-B ens-a-d0; do
  DRY=1 bash "$S/fly.sh" $bad > /dev/null; rc=$?; [ $rc = 8 ] || { echo "known-bad $bad rc=$rc (want 8)"; fail=1; }
done
echo "smoke override: $(SMOKE=1 DRY=1 bash "$S/fly.sh" ens-a-FB)"
[ $fail = 0 ] && echo "ROUTING OK ($n names, 3 KSEL exit 4, 8 known-bad exit 8)"
exit $fail
