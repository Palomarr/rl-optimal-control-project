# T10 mutant battery (Claude only). Each mutant must turn tests/test_gpusim_layout_pool.py red; an EXIT trap restores.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
set +e
D=dreamnav/gpusim/layout_pool.py
cp $D /tmp/t10p.bak; trap "cp /tmp/t10p.bak $D" EXIT
mut() {  # mut <name> <old> <new>: exact single replacement, then run the tests and restore
  $PY - "$D" "$2" "$3" <<'PY' || { echo "$1: NOT APPLIED"; return; }
import sys
f, old, new = sys.argv[1:]
s = open(f).read()
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
PY
  r=$($PY -m pytest -q tests/test_gpusim_layout_pool.py 2>&1 | tail -1); echo "$1: $r"; cp /tmp/t10p.bak $D
}
mut a "centers = [rc[0].numpy()] + [np.asarray(c, dtype=np.float64).reshape(1, 3) for c, _ in layout[\"boxes\"]]" "centers = [np.asarray(c, dtype=np.float64).reshape(1, 3) for c, _ in layout[\"boxes\"]] + [rc[0].numpy()]"
mut b "    padded, lengths = pad_paths([p for row in rows for p in row[6]])" "    padded, lengths = pad_paths([p for row in rows for p in row[6]])
    for j, k in enumerate(lengths):
        padded[j, int(k):] = 0.0"
cmp $D /tmp/t10p.bak && echo restored
