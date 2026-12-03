source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/header.inc"
# T10 checks (as p10 t9_check.sh): check_flight.py on every flown name, then t10_check.py over all dirs.
# Optional $1 = names file (default t10_names.txt; pass t8_names.txt as the known-good).
set +e
NAMES=${1:-$S/t10_names.txt}
fail=0; dirs=()
for NAME in $(grep -v '^\s*$' "$NAMES"); do
  if grep -qx -- "$NAME" "$S/skip.txt" 2>/dev/null; then echo "skipped $NAME"; continue; fi
  R=$(DRY=1 bash "$S/fly.sh" $NAME); CKPT=${R%% | *}; read -r CTRL OFFSET EPISODES OUT EXTRA <<< "${R#* | }"
  PYTHONPATH=. $PY "$S/check_flight.py" $OUT $((1000000 + OFFSET)) $EPISODES $CTRL $CKPT $EXTRA 2>&1 | tail -1 | grep -q 'flight OK' || { echo "check_flight FAIL $NAME"; fail=1; }
  dirs+=("$OUT")
done
$PY "$S/t10_check.py" "${dirs[@]}" || fail=1
echo "T10 CHECK fail=$fail"
