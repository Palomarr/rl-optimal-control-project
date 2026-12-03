source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T0 step 5: goldens at HEAD. Skip-and-verify: an existing golden is never re-flown, only re-checked.
mkdir -p $G11; rm -rf /tmp/p11-t0g; mkdir -p /tmp/p11-t0g
fly() { if [ -e $2 ]; then echo "exists: verified $2"; else bash $1 $2; fi; }
echo "== gru head"; fly $S7/golden_fly.sh $G11/gru-B-head
$PY "$S7/compare_golden.py" $G10/gru-B-final $G11/gru-B-head && echo "GRU_GOOD pass" || echo "GRU_GOOD FAIL"
$PY "$S8/flip_success.py" $G10/gru-B-final /tmp/p11-t0g/gru-B-flip
if $PY "$S7/compare_golden.py" $G10/gru-B-final /tmp/p11-t0g/gru-B-flip > /tmp/p11-t0g/bad.out 2>&1; then echo "GRU_BAD unexpectedly passed"; else echo "GRU_BAD fails: $(tail -1 /tmp/p11-t0g/bad.out)"; fi
echo "== tfs head"; fly $S8/golden_tfs.sh $G11/tfs-head
$PY "$S7/compare_golden.py" $G10/tfs-final $G11/tfs-head && echo "TFS_GOOD pass" || echo "TFS_GOOD FAIL"
$PY "$S8/flip_success.py" $G10/tfs-final /tmp/p11-t0g/tfs-flip
if $PY "$S7/compare_golden.py" $G10/tfs-final /tmp/p11-t0g/tfs-flip > /tmp/p11-t0g/tbad.out 2>&1; then echo "TFS_BAD unexpectedly passed"; else echo "TFS_BAD fails: $(tail -1 /tmp/p11-t0g/tbad.out)"; fi
