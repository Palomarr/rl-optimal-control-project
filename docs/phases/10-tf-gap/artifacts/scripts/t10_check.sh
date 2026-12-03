source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10/header.inc"
# T10: score10.py selftest (known-good/known-bad per T), mutants in /tmp/p10-t10, PRED refusal (spec smoke 6).
set +e
rm -rf /tmp/p10-t10 && mkdir -p /tmp/p10-t10 && cp -r scripts dreamnav /tmp/p10-t10/ && cp "$S/score10.py" "$S/t10_mutants.py" /tmp/p10-t10/
(cd /tmp/p10-t10 && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/p10-t10 $PY -B score10.py --selftest; echo "selftest rc=$?")
(cd /tmp/p10-t10 && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/p10-t10 $PY -B t10_mutants.py /tmp/p10-t10)
P10_KGB=1 P10_FAKE_PRED=d74f030 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $PY -B "$S/score10.py" --out /tmp/p10-t10/kgb; echo "fake PRED rc=$? (want 6); out: $(ls /tmp/p10-t10/kgb 2>&1 | head -1)"
P10_FAKE_PRED=d74f030 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $PY -B "$S/score10.py" --out /tmp/p10-t10/nokgb > /dev/null; echo "fake PRED without KGB rc=$? (want 0, ignored); out: $(ls /tmp/p10-t10/nokgb)"
