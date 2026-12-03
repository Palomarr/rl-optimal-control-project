#!/bin/bash
# T9 validation of k0_select.py on scratch fixtures under /tmp/p11-ksel (never writes runs/phase11 or the artifact).
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 9
PY=~/venvs/dreamnav/bin/python; export PYTHONPATH=.
P="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11"; K="$P/k0_select.py"
T=/tmp/p11-ksel; rm -rf $T; mkdir -p $T/fx
art=docs/phases/11-ens-fallback/artifacts/ksel.json; run=runs/phase11/k0/ksel.json
pre="$(ls -l $art $run 2>&1)"
fail=0
want() {  # want LABEL OUTDIR K : literal fixture assertion on ksel.json
  $PY -c "import json,sys; k=json.load(open('$2/ksel.json'))['ksel']; sys.exit(0 if k == $3 else 1)" \
    && echo "ASSERT ok   $1: ksel == $3" || { echo "ASSERT FAIL $1: ksel != $3"; return 1; }
}
$PY "$P/t9_ksel_fixtures.py" $T/fx > $T/want.txt || exit 9
for fx in k1wins k2wins tie_c tie_all; do
  w=$(awk -v f=$fx '$1==f{print $2}' $T/want.txt)
  echo "== $fx (expect $w)"; $PY "$K" --root $T/fx/$fx --out $T/out-$fx 2>&1 | grep -v '^episode '; rc=${PIPESTATUS[0]}
  echo "exit=$rc"; [ $rc = 0 ] || fail=1
  want $fx $T/out-$fx $w || fail=1
  $PY "$P/ksel.py" --pair $T/out-$fx/ksel.json $T/out-$fx/ksel.json > /dev/null; echo "ksel.py --pair reads it: exit $?"
done
echo "== known-bad: swapped k_select arguments (mutant) on k1wins; the literal assertion must FAIL"
sed 's/k_select(k2, k1)/k_select(k1, k2)/' "$K" > $T/k0_select_swapped.py
cmp -s "$K" $T/k0_select_swapped.py && { echo "mutant not applied"; fail=1; }
$PY $T/k0_select_swapped.py --root $T/fx/k1wins --out $T/out-swap 2>&1 | grep -v '^episode '; echo "exit=${PIPESTATUS[0]}"
want swapped $T/out-swap 1 && { echo "known-bad NOT caught"; fail=1; } || echo "known-bad caught"
echo "== known-bad: existing ksel.json -> exit 3, file unchanged"
mkdir -p $T/out-exists; printf 'sentinel\n' > $T/out-exists/ksel.json; h0=$(sha1sum < $T/out-exists/ksel.json)
$PY "$K" --root $T/fx/k1wins --out $T/out-exists; rc=$?; echo "exit=$rc"; [ $rc = 3 ] || fail=1
[ "$h0" = "$(sha1sum < $T/out-exists/ksel.json)" ] && echo "file unchanged" || { echo "FILE CHANGED"; fail=1; }
echo "== known-bad: fake PRED -> exit 6, nothing written"
NA=0123456789abcdef0123456789abcdef01234567
P11_KGB=1 P11_FAKE_PRED=$NA $PY "$K" --root $T/fx/k1wins --out $T/out-pred; rc=$?; echo "exit=$rc"; [ $rc = 6 ] || fail=1
[ -e $T/out-pred ] && { echo "WROTE (bad)"; fail=1; } || echo "nothing written"
P11_KGB=1 P11_FAKE_PRED=$(git rev-parse HEAD) $PY "$K" --root $T/fx/k1wins --out $T/out-head; rc=$?
echo "fake PRED = HEAD (ancestor): exit=$rc"; [ $rc = 6 ] || fail=1; [ -e $T/out-head ] && { echo "WROTE (bad)"; fail=1; }
echo "== known-bad: broken prefix (ens-a-K1 steps.csv edited) -> exit 5, nothing written"
$PY "$K" --root $T/fx/badprefix --out $T/out-bad 2>&1 | grep -v '^episode '; rc=${PIPESTATUS[0]}; echo "exit=$rc"
[ $rc = 5 ] || fail=1; [ -e $T/out-bad ] && { echo "WROTE (bad)"; fail=1; } || echo "nothing written"
[ "$pre" = "$(ls -l $art $run 2>&1)" ] && echo "real ksel.json / artifact untouched" || { echo "REAL FILES CHANGED"; fail=1; }
echo "OVERALL: $([ $fail = 0 ] && echo PASS || echo FAIL)"; exit $fail
