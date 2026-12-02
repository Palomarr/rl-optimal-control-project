source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09/header.inc"
# Known-good / known-bad for the T9 check: W0 names (good); W0 dir + a smoke dir (layouts differ); a copy with one
# success flipped True->False (rates mismatch).
set +e
bash "$S/t9_check.sh" "$S/w0_names.txt" | tail -2
SM=$(dirname "$(find ~/p09-smoke -name episodes.csv | head -1)"); echo "smoke dir $SM"
$PY "$S/t9_check.py" $R9/w0/tf-small-pcalw5-seed0-W0 $SM > /dev/null; echo "layout kgb rc=$? (want 1)"
rm -rf /tmp/p09-t9kgb && cp -r $R9/w0/tf-small-pcalw5-seed0-W0 /tmp/p09-t9kgb
$PY "$S/flip_success.py" /tmp/p09-t9kgb
$PY "$S/t9_check.py" $R9/w0/tf-small-pcalw5-seed0-W0 /tmp/p09-t9kgb | tail -1; echo "rates kgb rc=${PIPESTATUS[0]} (want 1)"
