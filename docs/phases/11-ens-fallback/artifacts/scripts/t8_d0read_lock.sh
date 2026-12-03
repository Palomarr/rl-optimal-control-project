#!/bin/bash
# lock-start check: force smoke episode 1950003 to timeout in a scratch copy; compare with an independent awk read.
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project" || exit 9
PY=~/venvs/dreamnav/bin/python; S=/mnt/c/Users/Palomar/Desktop/RL\&OC/Project/_scripts/p11/d0_read.py
SM=~/p11-smoke/fly/ens-a-D0; T=/tmp/p11-d0read-lock; rm -rf $T; mkdir -p $T/ens-a-D0
cp $SM/validity.csv $SM/summary.json $T/ens-a-D0/
grep -c . $SM/episodes.csv; awk -F, '$2==1950003{print "orig timeout="$5, "no_valid="$14}' $SM/episodes.csv
awk -F, 'BEGIN{OFS=","} $2==1950003{$3="False";$4="False";$5="True"} {print}' $SM/episodes.csv > $T/ens-a-D0/episodes.csv
ln -s $SM $T/ens-c-D0; ln -s $SM $T/gru-ens-D0
awk -F, '$2==1950003{print $3}' $SM/validity.csv | awk 'NR>1 && $1!=p+1{s=$1} NR==1{s=$1} {p=$1; n++} END{print "awk trailing-run start="s, "last="p, "rows="n}'
PYTHONPATH=. $PY "$S" --root $T --out $T/out >/dev/null; echo "exit=$?"
$PY -c "import json;print(json.load(open('$T/out/d0.json'))['per_flight']['E-a']['locks'])"
