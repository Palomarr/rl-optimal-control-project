source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# prefix_runs.sh PAIRS_FILE (plan T5, rev 2 A7 / rev 3a): one "REF NEW" pair per line; runs the flight-level
# prefix_check.py on each and prints per pair: exit, episodes compared (first-zero episode index + 1, or all),
# whether REF has a zero row (0/1; summed at the end). Any exit 1 or 2 -> "prefix broken" (stop and ask); exit 0 overall only if every pair is 0.
set +e
broken=0; total=0; pairs=0
while read -r REF NEW; do
  [ -z "$REF" ] && continue
  pairs=$((pairs + 1))
  out=$($PY "$S/prefix_check.py" "$REF" "$NEW" 2>&1); rc=$?
  eps=$(echo "$out" | grep -c '^episode .*first_zero_step')
  zeros=$(echo "$out" | grep -c '^episode .*first_zero_step [0-9]')
  total=$((total + zeros))
  echo "pair $(basename "$REF") -> $(basename "$NEW"): exit $rc; episodes compared $eps; REF zero row $zeros"
  [ $rc = 0 ] || { broken=1; echo "$out" | grep -E "DIFFERS|rows|differ" | head -3 | sed 's/^/   /'; }
done < "$1"
[ $pairs = 0 ] && { echo "no pairs compared; refusing"; exit 2; }
echo "pairs whose REF flight has a zero row (summed): $total"
[ $broken = 0 ] && echo "PREFIX OK" || echo "prefix broken"
exit $broken
