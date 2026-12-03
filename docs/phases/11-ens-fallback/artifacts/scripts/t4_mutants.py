"""t4_mutants.py RULES NAME: apply T4 mutant NAME to the given phase11_rules.py copy in place (scratch only)."""
import sys
from pathlib import Path

MUTANTS = {
    "F2ge": [("sum_clause = 2 * gain >= removed", "sum_clause = 2 * gain > removed")],
    "F4frac": [("ea >= Fraction(4, 5) and ge >= Fraction(4, 5)", "ea >= Fraction(3, 4) and ge >= Fraction(3, 4)")],
    "F6ge": [("elif removed_fb >= removed_k:", "elif removed_fb > removed_k:")],
    "F6le": [("elif 2 * removed_fb <= removed_k:", "elif 2 * removed_fb < removed_k:")],
    "F1each": [('f["T"] <= 2', 'f["T"] <= 3')],
    "D0bge": [("ea >= Fraction(1, 2)", "ea > Fraction(1, 2)")],
    "Ktie": [('return 1 if _total(k1_arm, "C") < _total(k2_arm, "C") else 2',
              'return 1 if _total(k1_arm, "C") < _total(k2_arm, "C") else 1')],
    "McDir": [('"and_ahead": p < 0.05 and c > b}', '"and_ahead": p < 0.05}')],
    "F0ge": [("total >= 8", "total > 8")],
    "F1nv": [("sum_nv = 4 * ksel_nv <= and_nv", "sum_nv = 4 * ksel_nv < and_nv")],
    "F3all": [('all(ksel_closed[name]["closed"] for name in targets)', 'all(ksel_closed[name]["closed"] for name in names)')],
    "F6zero": [("if removed_k <= 0:", "if removed_k < 0:")],
    "Nany": [('int(row["n_any"]) >= 1', 'int(row["n_any"]) > 1')],
    "R150": [("    if len(rows) != 150:\n", "    if False:\n")],
    "Rone": [("        if success + collision + timeout != 1:\n", "        if False:\n")],
    "P150": [('    if len(and_flight["map"]) != 150 or len(ksel_flight["map"]) != 150:\n', "    if False:\n")],
    "F3sub": [('    if not set(names) <= {"E-a", "E-c"}:\n', "    if False:\n")],
}
path, name = Path(sys.argv[1]), sys.argv[2]
text = path.read_text()
for old, new in MUTANTS[name]:
    assert text.count(old) == 1, (name, old)
    text = text.replace(old, new)
path.write_text(text)
