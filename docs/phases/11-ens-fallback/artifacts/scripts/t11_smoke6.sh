source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# Spec smoke 6: score11.py refuses without PRED (exit 6, nothing written). Fake PRED = a non-ancestor sha (want 6, no file);
# fake PRED = HEAD (an ancestor: the hook refuses it outright, want 6, no file).
set +e
O=/tmp/p11-smoke6; rm -rf $O
P11_KGB=1 P11_FAKE_PRED=0123456789abcdef0123456789abcdef01234567 PYTHONPATH=. $PY -B "$S/score11.py" --out $O 2>&1 | tail -1
echo "non-ancestor fake: rc=${PIPESTATUS[0]} written=$([ -e $O ] && echo yes || echo no) (want 6 no)"
P11_KGB=1 P11_FAKE_PRED=$(git rev-parse HEAD) PYTHONPATH=. $PY -B "$S/score11.py" --out $O 2>&1 | tail -1
echo "ancestor fake: rc=${PIPESTATUS[0]} written=$([ -e $O ] && echo yes || echo no) (want 6 no)"
