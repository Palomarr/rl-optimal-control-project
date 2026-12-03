source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
set +e
$PY -m pytest -q tests/test_phase11_ranges.py 2>&1 | grep -E "^E  .*Error|passed|failed" | head -5
$PY "$S/span_smoke.py" 2>&1 | tail -1; echo "smoke rc=${PIPESTATUS[0]}"
$PY "$S/span_smoke_bad.py" 2>&1 | tail -1; echo "bad rc=${PIPESTATUS[0]}"
