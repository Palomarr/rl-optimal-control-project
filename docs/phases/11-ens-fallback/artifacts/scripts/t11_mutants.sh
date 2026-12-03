source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T11 mutants in scratch /tmp/p11-t11 (never the repo tree): copy scripts/ + score11.py, mutate the copy.
# Killed = score11.py --selftest exits non-zero. The unmutated copy must exit 0 first.
set +e
R="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
M=/tmp/p11-t11; rm -rf $M; mkdir -p $M/scripts
cp $R/scripts/*.py $M/scripts/; ln -s $R/runs $M/runs
cd $M
cp "$S/score11.py" score11.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $PY score11.py --selftest > /dev/null 2>&1; echo "unmutated: selftest exit $?"
for m in F1third McDir F3Eb F6swap; do
  cp "$R/scripts/phase11_rules.py" scripts/phase11_rules.py; cp "$S/score11.py" score11.py
  f=score11.py; case $m in F3Eb) ;; *) f=scripts/phase11_rules.py;; esac
  $PY "$S/t11_mutants.py" $f $m > /dev/null || { echo "$m: APPLY FAILED"; continue; }
  out=$(PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $PY score11.py --selftest 2>&1); rc=$?
  [ $rc != 0 ] && echo "$m: KILLED ($(echo "$out" | grep -c '^FAIL') fixtures fail)" || echo "$m: SURVIVED"
done
cd /; rm -rf $M
