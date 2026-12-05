source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
$PY -m pytest -q "$@" 2>&1 | tail -15
