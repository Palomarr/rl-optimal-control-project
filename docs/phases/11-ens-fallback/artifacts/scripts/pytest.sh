source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
$PY -m pytest -q "$@" 2>&1 | tail -15
