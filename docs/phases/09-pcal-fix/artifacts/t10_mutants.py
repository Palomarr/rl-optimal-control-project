"""Run T10 score9.py mutants (selftest must fail on each) against a scratch copy (never the shared tree)."""
import subprocess, sys
from pathlib import Path

root = Path(sys.argv[1])
SC = "score9.py"
M = {
 "1 P1 on 5 seeds": [(SC, 'rules.p1(col(x, "timeouts"), col(pcal, "timeouts"))',
                      'rules.p1(col(x, "timeouts")[:5] + [0], col(pcal, "timeouts")[:5] + [25])')],
 "2 margin 8": [(SC, "MARGIN = 16", "MARGIN = 8")],
 "3 P3 counts pro-X significance": [(SC, '"pcal_only", "x_only")', '"x_only", "pcal_only")')],
 "4 P4 rows reversed": [(SC, "pair_row(tf[\"succ\"][s], x[\"succ\"][s])", "pair_row(x[\"succ\"][s], tf[\"succ\"][s])")],
 "5 P4 held on not worse": [(SC, 'v2["verdict"] == "improvement"', 'v2["verdict"] != "worse"')],
}
good = (root / SC).read_text()
cmd = [sys.executable, "-B", SC, "--selftest"]
try:
    for name, edits in M.items():
        text = good
        for _, old, new in edits:
            assert text.count(old) == 1, (name, old)
            text = text.replace(old, new)
        (root / SC).write_text(text)
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip().splitlines()
        print(f"mutant {name:34s}: {'KILLED' if r.returncode else 'SURVIVED'}  {out[-1] if out else ''}")
finally:
    (root / SC).write_text(good)
    print("restored")
