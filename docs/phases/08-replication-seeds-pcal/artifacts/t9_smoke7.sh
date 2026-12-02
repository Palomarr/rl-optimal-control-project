# Phase 08 T9 live smoke 7: check_flight.py on every flown name, identical sorted layout lists, S/C/T counts.
source '/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p08/header.inc'
fail=0; dirs=()
while read -r NAME; do
  [ -z "$NAME" ] && continue
  if grep -qx "$NAME" "$S/skip.txt" 2>/dev/null; then echo "skipped $NAME"; continue; fi
  read -r CKPT CTRL OFFSET EPISODES OUT < <(DRY=1 bash "$S/fly.sh" "$NAME")
  $PY "$S/check_flight.py" $OUT $((1000000 + OFFSET)) $EPISODES $CTRL $CKPT || fail=1
  dirs+=("$OUT")
done < "$S/t9_names.txt"
$PY - "${dirs[@]}" <<'EOF' || fail=1
import csv, sys
lists = {}
for d in sys.argv[1:]:
    rows = list(csv.DictReader(open(f"{d}/episodes.csv", newline="")))
    lists[d] = sorted(int(r["layout_id"]) for r in rows)
    n = lambda k: sum(r[k] == "True" for r in rows)
    print(f"{d.split('/')[-1]:24s} S={n('success'):3d} C={n('collision'):3d} T={n('timeout'):3d}")
ref = next(iter(lists.values()))
bad = [d for d, l in lists.items() if l != ref]
print(f"{len(lists)} flights; layout lists identical: {not bad}")
sys.exit(1 if bad else 0)
EOF
echo "SMOKE7 fail=$fail"
