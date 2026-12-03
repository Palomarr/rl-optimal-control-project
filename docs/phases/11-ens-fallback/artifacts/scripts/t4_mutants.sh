source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T4 mutants in scratch /tmp/p11-t4 (never the repo tree): copy scripts/ + the T4 test, mutate the copy's phase11_rules.py.
# Killed = T4 unit tests fail OR t4_fixtures.py (real phase 10 data via runs/ symlink) exits non-zero.
set +e
R="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
M=/tmp/p11-t4; rm -rf $M; mkdir -p $M/scripts $M/tests
cp $R/scripts/*.py $M/scripts/; cp $R/tests/test_phase11_rules.py $M/tests/; ln -s $R/runs $M/runs
cd $M
u=$($PY -m pytest -q tests/test_phase11_rules.py -p no:cacheprovider 2>&1 | tail -1); $PY "$S/t4_fixtures.py" > /dev/null 2>&1; echo "unmutated: $u; fixtures exit $?"
for m in F2ge F4frac F6ge F6le F1each D0bge Ktie McDir F0ge F1nv F3all F6zero Nany R150 Rone P150 F3sub; do
  cp "$R/scripts/phase11_rules.py" scripts/phase11_rules.py
  $PY "$S/t4_mutants.py" scripts/phase11_rules.py $m > /dev/null || { echo "$m: APPLY FAILED"; continue; }
  out=$($PY -m pytest -q tests/test_phase11_rules.py -p no:cacheprovider 2>&1 | tail -1)
  $PY "$S/t4_fixtures.py" > /dev/null 2>&1; fx=$?
  case "$out" in *failed*|*error*) t=1;; *) t=0;; esac
  if [ $t = 1 ] || [ $fx != 0 ]; then echo "$m: KILLED (tests: $out; fixtures exit $fx)"; else echo "$m: SURVIVED (tests: $out; fixtures exit $fx)"; fi
done
cd /; rm -rf $M
