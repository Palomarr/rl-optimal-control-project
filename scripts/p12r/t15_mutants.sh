# T15 mutant battery for the fp32-tolerance plumbing (Claude only). Each must turn tests/test_gpusim_gate.py red.
source "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project/scripts/p12r/header.inc"
set +e
G=dreamnav/gpusim/gate.py
cp $G /tmp/t15g.bak; trap "cp /tmp/t15g.bak $G" EXIT
mut() {  # mut <name> <file> <old> <new>: exact single replacement, then run the tests and restore
  $PY - "$2" "$3" "$4" <<'PY' || { echo "$1: NOT APPLIED"; return; }
import sys
f, old, new = sys.argv[1:]
s = open(f).read()
assert s.count(old) == 1, s.count(old)
open(f, "w").write(s.replace(old, new))
PY
  r=$($PY -m pytest -q -p no:warnings tests/test_gpusim_gate.py 2>&1 | tail -1); echo "$1: $r"
  cp /tmp/t15g.bak $G
}
# a: both halves the same; b: halves overlap by one; c: one permutation for every sample set; d: e1 not split;
# e: unknown override keys accepted; f: tap ignores the TAP switch
mut a $G 'perm[:n // 2] if SPLIT == "calib" else perm[n // 2:]' 'perm[:n // 2] if SPLIT == "calib" else perm[:n // 2]'
mut b $G 'perm[:n // 2] if SPLIT == "calib" else perm[n // 2:]' 'perm[:n // 2 + 1] if SPLIT == "calib" else perm[n // 2:]'
mut c $G 'np.random.default_rng([SPLIT_SEED, zlib.crc32(tag.encode())])' 'np.random.default_rng(SPLIT_SEED)'
mut d $G '    keep = _half(len(x["rpm"]), "e1")' '    keep = np.arange(len(x["rpm"]))'
mut e $G '        if k not in into:
            raise KeyError(k)' '        if k not in into:
            into[k] = {}'
mut f $G '    if TAP is not None:
        TAP[name]' '    if True:
        TAP[name]'
