source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T2 mutants in scratch /tmp/p11-t2 (never the repo tree): copy dreamnav/ + tests/, mutate the copy's planner.py.
set +e
M=/tmp/p11-t2; rm -rf $M; mkdir -p $M
cp -r dreamnav tests pyproject.toml $M/ 2>/dev/null; cp -r dreamnav tests $M/
cd $M
$PY -m pytest -q -x tests/test_ensemble.py -p no:cacheprovider 2>&1 | tail -1 | sed 's/^/unmutated: /'
for m in M7 M8 M9g-in M9g-out M9s-in M9s-out M9ll-in M9ll-out M9lh-in M9lh-out M9i M13 M15; do
  cp "$OLDPWD/dreamnav/planner.py" dreamnav/planner.py
  $PY "$S/t2_mutants.py" dreamnav/planner.py $m > /dev/null || { echo "$m: APPLY FAILED"; continue; }
  out=$($PY -m pytest -q tests/test_ensemble.py -p no:cacheprovider 2>&1 | tail -1)
  case "$out" in *failed*|*error*) echo "$m: KILLED ($out)";; *) echo "$m: SURVIVED ($out)";; esac
  grep -h "^FAILED" <($PY -m pytest -q tests/test_ensemble.py -p no:cacheprovider 2>&1) | sed 's/ - .*//' | head -3 | sed "s/^/   $m /"
done
cp "$OLDPWD/dreamnav/planner.py" dreamnav/planner.py
