source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
$PY -m pytest -q tests/test_phase11_rules.py 2>&1 | tail -1
$PY -m pytest -q -x 2>&1 | tail -1
$PY "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/t4_fixtures.py" 2>&1 | tail -25; echo "fixtures exit ${PIPESTATUS[0]}"
