source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
# T10: score phase 10 into docs/phases/10-tf-gap/artifacts/score.json.
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $PY -B "$S/score10.py"; echo "score10 rc=$?"
