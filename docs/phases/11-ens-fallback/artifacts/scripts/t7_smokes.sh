source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T7 step 2 (plan T5 smokes, rev 2 A4/A5/A7): SMOKE=1 flights, goldens / prefix against the T0 E-a reference,
# dirty-tree refusal (exit 5) with a temporary untracked probe in scripts/ (removed on exit).
set +e
REF=~/p11-smoke/ref/ens-a; F=~/p11-smoke/fly; bad=0
for n in ens-a-AND ens-a-D0 ens-a-FB ens-a-K2 gru-B-seed0; do
  test -e $F/$n && { echo "$F/$n exists; refusing to reuse"; exit 3; }
done
for n in ens-a-AND ens-a-D0 ens-a-FB ens-a-K2 gru-B-seed0; do
  SECONDS=0; out=$(SMOKE=1 bash "$S/fly.sh" $n 2>&1); rc=$?
  echo "smoke $n rc=$rc ${SECONDS}s: $(echo "$out" | grep -E '^flight OK|FAIL' | head -2 | tr '\n' ' ')"
  [ $rc = 0 ] && echo "$out" | grep -q "^flight OK" || bad=$((bad + 1))
done
for n in ens-a-AND ens-a-D0; do
  $PY "$S7/compare_golden.py" $REF $F/$n > /tmp/p11-cg.out 2>&1; rc=$?
  echo "golden ref vs $n rc=$rc: $(tail -1 /tmp/p11-cg.out)"; [ $rc = 0 ] || bad=$((bad + 1))
done
printf '%s %s\n' $REF $F/ens-a-FB $REF $F/ens-a-K2 > /tmp/p11-pairs
bash "$S/prefix_runs.sh" /tmp/p11-pairs; rc=$?; echo "prefix_runs rc=$rc"; [ $rc = 0 ] || bad=$((bad + 1))
P=scripts/p11_dirty_probe.txt; test -e $P && { echo "$P exists"; exit 1; }
trap 'rm -f "$P"' EXIT
echo probe > $P
SMOKE=1 bash "$S/fly.sh" ens-c-AND > /tmp/p11-dirty.out 2>&1; rc=$?; rm -f $P
echo "dirty scripts/ refusal rc=$rc (want 5): $(tail -1 /tmp/p11-dirty.out)"; [ $rc = 5 ] || bad=$((bad + 1))
test -e $F/ens-c-AND && { echo "FAIL dirty refusal left output"; bad=$((bad + 1)); }
echo "T7 SMOKES: $bad failures"
exit $bad
