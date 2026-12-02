"""T11 mutant battery: each mutant of score8.py, written to /tmp, must FAIL --selftest; the original must pass."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "score8.py"
MUTANTS = {
    "R1 scored on seeds 0-5": ("R1_SEEDS = (3, 4, 5)", "R1_SEEDS = tuple(range(6))"),
    "margin 8 instead of 16": ("MARGIN = 16", "MARGIN = 8"),
    "risk-term branch without M1": ("if m1 and m2 and (m3 or m5):", "if m2 and (m3 or m5):"),
}
text = SRC.read_text()
bad = 0
rc = subprocess.run([sys.executable, str(SRC), "--selftest"], capture_output=True, text=True).returncode
print(f"original selftest rc={rc} (want 0)")
bad += rc != 0
for name, (old, new) in MUTANTS.items():
    assert text.count(old) == 1, name
    path = Path("/tmp/p08-t11") / "score8.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace(old, new))
    rc = subprocess.run([sys.executable, str(path), "--selftest"], capture_output=True, text=True).returncode
    print(f"mutant {name}: selftest rc={rc} ({'killed' if rc != 0 else 'SURVIVED'})")
    bad += rc == 0
sys.exit(1 if bad else 0)
