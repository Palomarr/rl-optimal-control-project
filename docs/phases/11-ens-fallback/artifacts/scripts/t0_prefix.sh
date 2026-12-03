source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T0 step 7: prefix_check.py known-good (REF vs itself) and two known-bads on copies in /tmp/p11-t0p.
set +e
R=~/p11-smoke/ref/ens-a; T=/tmp/p11-t0p; rm -rf $T; mkdir -p $T
$PY "$S/prefix_check.py" $R $R; echo "GOOD self rc=$?"
$PY "$S/prefix_kgb.py" $R $T/before before && { $PY "$S/prefix_check.py" $R $T/before | grep DIFFERS; echo "BAD before-first-zero rc=${PIPESTATUS[0]} (want 1)"; }
$PY "$S/prefix_kgb.py" $R $T/at at && { $PY "$S/prefix_check.py" $R $T/at > /dev/null; echo "BAD at-first-zero rc=$? (want 0: row excluded by design)"; }
