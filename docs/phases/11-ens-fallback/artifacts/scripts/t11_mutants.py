"""t11_mutants.py FILE NAME: apply T11 mutant NAME to the given scratch copy (phase11_rules.py or score11.py) in place."""
import sys
from pathlib import Path

MUTANTS = {  # name -> (file basename, [(old, new)])
    "F1third": ("phase11_rules.py", [("sum_t = 4 * ksel_t <= and_t", "sum_t = 3 * ksel_t <= and_t"),
                                     ("sum_nv = 4 * ksel_nv <= and_nv", "sum_nv = 3 * ksel_nv <= and_nv")]),
    "McDir": ("phase11_rules.py", [('"and_ahead": p < 0.05 and c > b}', '"and_ahead": p < 0.05}')]),
    # F3 judged against the wrong flight: E-c's Ksel slot reads E-a's (= ens-b-B in the selftest F3 fixture)
    "F3Eb": ("score11.py", [('{e: ksel_arm[e]["map"] for e in ("E-a", "E-c")})',
                            '{"E-a": ksel_arm["E-a"]["map"], "E-c": ksel_arm["E-a"]["map"]})')]),
    "F6swap": ("phase11_rules.py", [('read = "movement suffices"', 'read = "TMP"'),
                                    ('read = "favours aggregation"', 'read = "movement suffices"'),
                                    ('read = "TMP"', 'read = "favours aggregation"')]),
}
path, name = Path(sys.argv[1]), sys.argv[2]
target, edits = MUTANTS[name]
assert path.name == target, (name, path)
text = path.read_text()
for old, new in edits:
    assert text.count(old) == 1, (name, old)
    text = text.replace(old, new)
path.write_text(text)
