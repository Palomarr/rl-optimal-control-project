source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p09/header.inc"
# T9 checks: check_flight.py on every flown name (--cw for W names), then t9_check.py over all dirs.
# Optional $1 = names file (default t9_names.txt; pass w0_names.txt as a known-good, a doctored copy as known-bad).
set +e
NAMES=${1:-$S/t9_names.txt}
fail=0; dirs=()
for NAME in $(grep -v '^\s*$' "$NAMES"); do
  if grep -qx -- "$NAME" "$S/skip.txt" 2>/dev/null; then echo "skipped $NAME"; continue; fi
  read -r CKPT CTRL OFFSET EPISODES OUT CW < <(DRY=1 bash "$S/fly.sh" $NAME)
  NOFB=""; [ "$CW" != - ] && NOFB="--cw $CW"
  PYTHONPATH=. $PY "$S/check_flight.py" $OUT $((1000000 + OFFSET)) $EPISODES $CTRL $CKPT $NOFB | tail -1 | grep -q 'flight OK' || { echo "check_flight FAIL $NAME"; fail=1; }
  dirs+=("$OUT")
done
$PY "$S/t9_check.py" "${dirs[@]}" || fail=1
echo "T9 CHECK fail=$fail"
