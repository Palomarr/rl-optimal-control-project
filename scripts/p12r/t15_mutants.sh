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
# g: minimum counts not scaled to the half (8bcd83e); A12: h truncation excused; i later horizons keep the ended row;
# j: band test ignores E4's band; k: excused-row limit ignored; l: pos read after the autoreset
mut g $G '    if SPLIT is None:
        return n
    return n // 2' '    if True:
        return n
    return n // 2'
mut h $G '                    else:
                        off_end.append(float("inf"))
            alive' '                    else:
                        off_end.append(0.0)
            alive'
mut i $G '            alive &= ~ended & ~bullet_end' '            alive &= ~bullet_end'
mut j $G '    excused = off_end <= band' '    excused = off_end <= 1.0'
mut k $G '"ends.excused": n_exc <= limit,' '"ends.excused": True,'
mut l $G 'got = {"pos": _np(info["position"])' 'got = {"pos": _np(sim.rigid.pos)'
# A12 mirror case: m Bullet-only end ignored; n e5h_end not split; o limit not pooled over both sets; p a different
# end cause agreed; q Bullet collision row's terminal pos compared (spec P1.2); r Bullet-only truncation excused
mut m $G '                        n_bullet_only += 1
                        if b == "collision":' '                        continue
                        if b == "collision":'
mut n $G '    end_starts = [end_starts[i] for i in _half(len(end_starts), "e5h_end")]' '    end_starts = end_starts'
mut o $G 'E5H_ENDS["frac"] * (n_reg + n_end)' 'E5H_ENDS["frac"] * n_reg'
mut p $G '!= b:' '== "never":'
mut q $G '[r])[alive & ~bcoll])' '[r])[alive])'
mut r $G '                        else:
                            off_end.append(float("inf"))
                        continue' '                        else:
                            off_end.append(0.0)
                        continue'
# s: every Bullet end row skips the h_b comparison, success included (only a collision may)
mut s $G 'bcoll = bullet_end & np.asarray(log["collision"], dtype=bool)[r]' 'bcoll = bullet_end'
