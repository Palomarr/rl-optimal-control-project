source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# Known-good / known-bad for the T10 check: T8 names (good, fail=0) and T9 names (good, quorum flights);
# a T8 dir + a smoke dir (layouts differ) rc 1 with "layout list differs";
# a copy with one success flipped True->False rc 1 with "summary rates != episode counts" (reason checked: a crash is not a pass).
set +e
bash "$S/t10_check.sh" "$S/t8_names.txt" | tail -1
bash "$S/t10_check.sh" "$S/t9_names.txt" | tail -1
SM=~/p11-smoke/fly/ens-a-AND
out=$($PY "$S/t10_check.py" $R11/k0/ens-a-FB $SM 2>&1); rc=$?
echo "layout kgb rc=$rc reason=$(echo "$out" | grep -c 'FAIL .*layout list differs') (want 1 1)"
rm -rf ~/p11-t10kgb && cp -r $R11/k0/ens-a-FB ~/p11-t10kgb
$PY "$S/../p09/flip_success.py" ~/p11-t10kgb
out=$($PY "$S/t10_check.py" $R11/k0/ens-a-FB ~/p11-t10kgb 2>&1); rc=$?
echo "rates kgb rc=$rc reason=$(echo "$out" | grep -c 'FAIL p11-t10kgb summary rates') (want 1 1)"
rm -rf ~/p11-t10kgb
