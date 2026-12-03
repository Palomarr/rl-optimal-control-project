"""Run T10 score10.py mutants (selftest must fail on each) in a scratch copy (never the shared tree).
Mutants 2-3 edit the scratch copy of scripts/phase10_rules.py only (the real rules are frozen by PRED)."""
import subprocess, sys
from pathlib import Path

root = Path(sys.argv[1])
SC, RU = "score10.py", "scripts/phase10_rules.py"
M = {
 "1 T2 on E-b instead of E-c": [(SC, 'rules.t2(gru, ens["E-a"], ens["E-c"])', 'rules.t2(gru, ens["E-a"], ens["E-b"])')],
 "2 T3 margin 1/2 -> 1": [(RU, '"holds": 2 * ens_range <= null_range,', '"holds": ens_range <= null_range,')],
 "3 T5 without S-rest margin": [(RU, 'sel_mean >= rest_mean + 16', 'sel_mean >= rest_mean')],
 "4 T2 testable when T0 fails": [(SC, 'verdict(t2["holds"]) if t0["holds"] else NT', 'verdict(t2["holds"])')],
 "5 E-b members s6-8": [(SC, '"E-b": (3, 4, 5)', '"E-b": (6, 7, 8)')],
 "6 T5 ignores S0": [(SC, 'testable5 = t0["holds"] and screen["s0_holds"]', 'testable5 = t0["holds"]')],
}
good = {f: (root / f).read_text() for f in (SC, RU)}
cmd = [sys.executable, "-B", SC, "--selftest"]
r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
print(f"unmutated: rc={r.returncode} {r.stdout.strip().splitlines()[-1]}")
try:
    for name, edits in M.items():
        texts = dict(good)
        for f, old, new in edits:
            assert texts[f].count(old) == 1, (name, old)
            texts[f] = texts[f].replace(old, new)
        for f, t in texts.items():
            (root / f).write_text(t)
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip().splitlines()
        print(f"mutant {name:30s}: {'KILLED' if r.returncode else 'SURVIVED'}  {out[-1] if out else ''}")
finally:
    for f, t in good.items():
        (root / f).write_text(t)
    print("restored")
