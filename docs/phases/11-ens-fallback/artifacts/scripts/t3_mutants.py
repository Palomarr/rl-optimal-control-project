"""t3_mutants.py PLANNER NAME: apply T3 mutant NAME to the given planner.py copy in place (scratch only)."""
import sys
from pathlib import Path

KEEP = "keep = torch.stack(finites).all(0) & torch.isfinite(plain) & (actions[:, 0] != 0).any(-1)"
WHERE = "pick.append(torch.where(keep, plain, torch.full_like(plain, -torch.inf)))"
BETTER = 'if float(pool[0][top]) > pick.get("score", -float("inf")):'
TAKE = '            best_sequence, best_prediction, best_risk = pick["sequence"], pick["prediction"], pick["risk"]\n'
COUNT = '        if picked:\n            self.fallback_reasons["best_mean"] += 1\n'
MUTANTS = {
    "B1": [(KEEP, "keep = torch.isfinite(plain) & (actions[:, 0] != 0).any(-1)")],
    "B2": [(KEEP, "keep = torch.stack(finites).all(0) & torch.isfinite(plain)")],
    "B3": [(WHERE, "pick.append(plain * keep)")],
    "B4": [(BETTER, "if True:")],
    "B5": [(BETTER, 'if "score" not in pick:')],
    "B6": [(COUNT, ""), (TAKE, TAKE + '            self.fallback_reasons["best_mean"] += 1\n')],
    "B7": [("        if best_risk > self.risk_threshold:", "        if best_risk > self.risk_threshold and not picked:")],
    "B8": [(COUNT, COUNT + '            self.fallback_reasons["no_valid_candidate"] += 1\n')],
    "B9": [(KEEP, KEEP + " & valid")],
    "B10": [("            plain = torch.stack(scores).mean(0)\n", "            plain = score.clone()\n")],
}
path, name = Path(sys.argv[1]), sys.argv[2]
text = path.read_text()
for old, new in MUTANTS[name]:
    assert text.count(old) == 1, (name, old)
    text = text.replace(old, new)
path.write_text(text)
