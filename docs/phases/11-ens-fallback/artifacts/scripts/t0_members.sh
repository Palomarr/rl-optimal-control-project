source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T0 step 4: EA/EC/GE equal the members of the phase 10 ensemble configs; known-bad = EA with seeds 0 and 1 swapped.
set +e
$PY "$S/members_check.py" $R10/ens/E-a/ensemble.json $EA; echo "E-a rc=$?"
$PY "$S/members_check.py" $R10/ens/E-c/ensemble.json $EC; echo "E-c rc=$?"
$PY "$S/members_check.py" $R10/ens/G-E/ensemble.json $GE; echo "G-E rc=$?"
SWAP="$TF6/tf-small/seed1/world-cal.pt $TF6/tf-small/seed0/world-cal.pt $TF6/tf-small/seed2/world-cal.pt"
$PY "$S/members_check.py" $R10/ens/E-a/ensemble.json $SWAP > /dev/null; echo "E-a swapped (known-bad) rc=$?"
