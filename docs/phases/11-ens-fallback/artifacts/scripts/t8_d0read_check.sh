#!/bin/bash
# T8 step 4 validation of d0_read.py on the T7 smoke D0 output (scratch only; never touches runs/phase11).
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 9
PY=~/venvs/dreamnav/bin/python
S=/mnt/c/Users/Palomar/Desktop/RL\&OC/Project/_scripts/p11/d0_read.py
SM=~/p11-smoke/fly/ens-a-D0
T=/tmp/p11-d0read
rm -rf $T; mkdir -p $T/good $T/bad
for d in ens-a-D0 ens-c-D0 gru-ens-D0; do ln -s $SM $T/good/$d; done
mkdir $T/bad/ens-a-D0; cp $SM/episodes.csv $SM/summary.json $T/bad/ens-a-D0/
$PY -c "
import csv,sys
r=list(csv.DictReader(open('$SM/validity.csv',newline='')))
w=csv.DictWriter(open('$T/bad/ens-a-D0/validity.csv','w',newline=''),fieldnames=list(r[0]))
w.writeheader(); [x.update(n_any='0') for x in r]; w.writerows(r)"
ln -s $SM $T/bad/ens-c-D0; ln -s $SM $T/bad/gru-ens-D0
art=docs/phases/11-ens-fallback/artifacts/d0.json; before=$(stat -c %Y $art 2>/dev/null || echo none)
echo "== known-good"; PYTHONPATH=. $PY "$S" --root $T/good --out $T/out-good; echo "exit=$?"
echo "== known-bad n_any=0"; PYTHONPATH=. $PY "$S" --root $T/bad --out $T/out-bad; echo "exit=$?"
$PY -c "import json;d=json.load(open('$T/out-bad/d0.json'));print('bad d0b.passes =',d['d0b']['passes'], d['d0b']['ea'])"
NA=0123456789abcdef0123456789abcdef01234567; echo "fake non-ancestor=$NA (no such commit; no non-ancestor commit exists in the repo)"
echo "== known-bad fake PRED"; P11_KGB=1 P11_FAKE_PRED=$NA PYTHONPATH=. $PY "$S" --root $T/good --out $T/out-pred; echo "exit=$?"
ls $T/out-pred 2>/dev/null && echo "WROTE (bad)" || echo "nothing written"
echo "== fake PRED = HEAD"; P11_KGB=1 P11_FAKE_PRED=$(git rev-parse HEAD) PYTHONPATH=. $PY "$S" --root $T/good --out $T/out-head; echo "exit=$?"
ls $T/out-head 2>/dev/null && echo "WROTE (bad)" || echo "nothing written"
echo "artifact mtime unchanged: $([ "$before" = "$(stat -c %Y $art 2>/dev/null || echo none)" ] && echo yes || echo NO)"
$PY -c "
import json;d=json.load(open('$T/out-good/d0.json'));print(list(d));f=d['per_flight']['E-a']
print({k:v for k,v in f.items() if k!='members'});print(f['members']['m0']);print(d['d0b'],d['f4'])"
