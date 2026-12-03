source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
# Known-good / known-bad for the T9 check: T8 names (good, fail=0); a T8 dir + a smoke dir (layouts differ) rc 1;
# a copy with one success flipped True->False (rates mismatch) rc 1.
set +e
bash "$S/t9_check.sh" "$S/t8_names.txt" | tail -1
SM=~/p10-smoke/fly/tf-small-seed6-B
$PY "$S/t9_check.py" $R10/screen/tf-small-seed6-SCR $SM > /dev/null; echo "layout kgb rc=$? (want 1)"
rm -rf ~/p10-smoke/t9kgb && cp -r $R10/screen/tf-small-seed6-SCR ~/p10-smoke/t9kgb
$PY "$S/../p09/flip_success.py" ~/p10-smoke/t9kgb
$PY "$S/t9_check.py" $R10/screen/tf-small-seed6-SCR ~/p10-smoke/t9kgb | tail -1; echo "rates kgb rc=${PIPESTATUS[0]} (want 1)"
