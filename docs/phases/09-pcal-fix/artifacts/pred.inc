# PRED guard: PRED is hard-coded; P09_FAKE_PRED replaces it only when P09_KGB=1 (known-bad hook, stricter only).
PRED=2b6c184a63873fa3ab196c0571667adf8d7766e9
[ "${P09_KGB:-}" = 1 ] && [ -n "${P09_FAKE_PRED:-}" ] && PRED=$P09_FAKE_PRED
git merge-base --is-ancestor $PRED HEAD 2>/dev/null || { echo "predictions not committed; refusing"; exit 6; }
