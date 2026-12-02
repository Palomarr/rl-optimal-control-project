source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09/header.inc"
# T10: score9.py selftest (known-good), mutants in /tmp/p09-t10, PRED refusal (live smoke 4: fake PRED exit 6).
set +e
rm -rf /tmp/p09-t10 && mkdir -p /tmp/p09-t10 && cp -r scripts dreamnav /tmp/p09-t10/ && cp "$S/score9.py" "$S/t10_mutants.py" /tmp/p09-t10/
(cd /tmp/p09-t10 && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/p09-t10 $PY -B score9.py --selftest; echo "selftest rc=$?")
(cd /tmp/p09-t10 && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/p09-t10 $PY -B t10_mutants.py /tmp/p09-t10)
P09_KGB=1 P09_FAKE_PRED=cff75cddec2b8427e43bd4c38ec9696824730af9 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $PY -B "$S/score9.py" --out /tmp/p09-t10/kgb; echo "fake PRED rc=$? (want 6); out exists: $(ls /tmp/p09-t10/kgb 2>&1 | head -1)"
