"""k0_select.py [--root DIR] [--out DIR] (plan T9, spec §3.4): freeze Ksel from the K0 flights.
Reads episodes.csv of ens-a-K2, ens-c-K2, ens-a-K1, ens-c-K1 under DIR (default runs/phase11/k0) and the AND reference
runs/phase10/ens-a-B, ens-c-B; K = phase11_rules.k_select({E-a, E-c K2}, {E-a, E-c K1}). Writes <out>/ksel.json
(out defaults to root) = {"ksel": K, "k2": .., "k1": .., "and": .., "early_read": .., ...} and, only with neither
flag, the byte-identical artifact copy docs/phases/11-ens-fallback/artifacts/ksel.json (read later by ksel.py).
Refusals (nothing written): exit 6 unless PRED is an ancestor of HEAD (P11_KGB=1 P11_FAKE_PRED=<sha> replaces PRED,
stricter only); exit 3 if <out>/ksel.json exists (with neither flag: also if the artifact exists); exit 5 unless
prefix_runs.sh on the 4 pairs (AND ens-{a,c}-B -> DIR/ens-{a,c}-K{1,2}) exits 0. The prefix step always runs."""
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "scripts")
import phase11_rules  # noqa: E402

PRED = "3cc2a0c7d49d945257b7ee94fc9282a354dd631d"
ROOT = Path("runs/phase11/k0")
AND_ROOT = Path("runs/phase10")
ART = Path("docs/phases/11-ens-fallback/artifacts/ksel.json")
PREFIX = "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11/prefix_runs.sh"
AND = {"E-a": "ens-a-B", "E-c": "ens-c-B"}
K2 = {"E-a": "ens-a-K2", "E-c": "ens-c-K2"}
K1 = {"E-a": "ens-a-K1", "E-c": "ens-c-K1"}


def ancestor(sha):
    return subprocess.run(["git", "merge-base", "--is-ancestor", sha, "HEAD"], capture_output=True).returncode == 0


def guard():
    pred = PRED
    if os.environ.get("P11_KGB") == "1" and os.environ.get("P11_FAKE_PRED"):
        if ancestor(os.environ["P11_FAKE_PRED"]):
            refuse("fake PRED is an ancestor of HEAD")
        pred = os.environ["P11_FAKE_PRED"]
    if not ancestor(pred):
        refuse("predictions not committed")


def refuse(why, code=6):
    print(f"k0_select: {why}; refusing", file=sys.stderr)
    sys.exit(code)


def prefix(root):
    pairs = "".join(f"{AND_ROOT / AND[name]} {root / k[name]}\n" for k in (K1, K2) for name in ("E-a", "E-c"))
    with tempfile.NamedTemporaryFile("w", suffix=".pairs", delete=False) as handle:
        handle.write(pairs)
    try:
        rc = subprocess.run(["bash", PREFIX, handle.name]).returncode
    finally:
        os.unlink(handle.name)
    if rc != 0:
        refuse(f"prefix_runs.sh exit {rc} on the 4 K0 pairs", 5)


def load(path):
    with open(path / "episodes.csv", newline="") as handle:
        return phase11_rules.flight(csv.DictReader(handle))


def arm(base, names):
    return {name: load(base / d) for name, d in names.items()}


def report(flights, names, base):
    out = {name: {"dir": str(base / names[name]), **{k: f[k] for k in ("S", "C", "T", "no_valid")}}
           for name, f in flights.items()}
    out["sum"] = {k: sum(f[k] for f in flights.values()) for k in ("S", "C", "T", "no_valid")}
    return out


def main(argv):
    guard()
    root, out = ROOT, None
    while argv:
        if argv[0] in ("--root", "--out") and len(argv) > 1:
            root, out = (Path(argv[1]), out) if argv[0] == "--root" else (root, Path(argv[1]))
            argv = argv[2:]
        else:
            sys.exit("usage: k0_select.py [--root DIR] [--out DIR]")
    real = root == ROOT and out is None
    dest = (out or root) / "ksel.json"
    if dest.exists():
        refuse(f"{dest} already exists", 3)
    if real and ART.exists():
        refuse(f"{ART} already exists", 3)
    prefix(root)
    k2, k1, and_arm = arm(root, K2), arm(root, K1), arm(AND_ROOT, AND)
    ksel = phase11_rules.k_select(k2, k1)
    chosen = k1 if ksel == 1 else k2
    ksel_t, and_t = sum(f["T"] for f in chosen.values()), sum(f["T"] for f in and_arm.values())
    result = {"ksel": ksel, "pred": PRED, "root": str(root),
              "rule": "higher summed E-a+E-c successes; tie -> fewer summed collisions; tie -> 2",
              "k2": report(k2, K2, root), "k1": report(k1, K1, root), "and": report(and_arm, AND, AND_ROOT),
              "early_read": {"note": "recorded early read, not a gate: summed Ksel timeouts <= 3",
                             "ksel_timeouts": ksel_t, "and_timeouts": and_t, "ksel_timeouts_le_3": ksel_t <= 3}}
    text = json.dumps(result, indent=1) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    if real:
        ART.write_text(text)
    print(f"ksel={ksel} (K2 S/C/T {result['k2']['sum']['S']}/{result['k2']['sum']['C']}/{result['k2']['sum']['T']}, "
          f"K1 {result['k1']['sum']['S']}/{result['k1']['sum']['C']}/{result['k1']['sum']['T']}); early read Ksel "
          f"timeouts {ksel_t} vs AND {and_t}; wrote {dest}" + (f" and {ART}" if real else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
