# PRED guard: PRED is hard-coded (NONE until T7 commits Part 20 -> every real/SMOKE flight refuses with 6).
# P11_FAKE_PRED replaces it only when P11_KGB=1 (known-bad hook, stricter only): a fake that IS an ancestor of HEAD
# (e.g. HEAD itself) is refused outright, so the hook can never make the guard pass.
PRED=3cc2a0c7d49d945257b7ee94fc9282a354dd631d
if [ "${P11_KGB:-}" = 1 ] && [ -n "${P11_FAKE_PRED:-}" ]; then
  git merge-base --is-ancestor "$P11_FAKE_PRED" HEAD 2>/dev/null && { echo "fake PRED is an ancestor of HEAD; refusing"; exit 6; }
  PRED=$P11_FAKE_PRED
fi
git merge-base --is-ancestor $PRED HEAD 2>/dev/null || { echo "predictions not committed; refusing"; exit 6; }
