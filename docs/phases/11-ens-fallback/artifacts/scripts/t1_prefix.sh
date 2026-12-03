source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# Rev 3a: flight-level prefix_check.py validation + smoke 2 re-check. Copies in /tmp/p11-t1p.
set +e
R=~/p11-smoke/ref/ens-a; T=/tmp/p11-t1p; rm -rf $T; mkdir -p $T
$PY "$S/prefix_check.py" $R $R > /dev/null; echo "GOOD self rc=$? (want 0)"
$PY "$S/prefix_check.py" $R ~/p11-smoke/t1/q2; echo "GOOD smoke2 q2 rc=$? (want 0)"
$PY "$S/prefix_kgb.py" $R $T/early early && { $PY "$S/prefix_check.py" $R $T/early | grep DIFFERS; echo "BAD episode-before-first-zero-episode rc=${PIPESTATUS[0]} (want 1)"; }
$PY "$S/prefix_kgb.py" $R $T/before before && { $PY "$S/prefix_check.py" $R $T/before | grep DIFFERS; echo "BAD before-first-zero-row rc=${PIPESTATUS[0]} (want 1)"; }
$PY "$S/prefix_kgb.py" $R $T/at at && { $PY "$S/prefix_check.py" $R $T/at > /dev/null; echo "at-first-zero-row rc=$? (want 0: row excluded)"; }
$PY "$S/prefix_kgb.py" $R $T/late late && { $PY "$S/prefix_check.py" $R $T/late > /dev/null; echo "after-first-zero-episode rc=$? (want 0: not compared)"; }
