"""t1_mutants.py PLANNER: apply T1 mutant NAME to the given planner.py copy in place (scratch only).
usage: t1_mutants.py PLANNER NAME"""
import sys
from pathlib import Path

W = 'masked = torch.where(stacked, torch.stack(scores), torch.zeros((), device=self.device))'
TIER = 'if best_sequence is None and quorum is not None and quorum < len(self.models):'
INC = '            if best_sequence is not None:\n                self.fallback_reasons["quorum_rescue"] += 1\n'
SEARCH = '        best_sequence, best_prediction, best_risk = self._search(obs)\n'
FLOWN = '        self.last_predictions = best_prediction.cpu().numpy()\n'
CALL = ('            if quorum is None:\n                scores, predictions, risks = self._rollout(obs, actions)\n'
        '            else:\n                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum)\n')
MUTANTS = {
    "M1": [(W, 'masked = torch.stack(scores) * stacked')],
    "M2": [('score = masked.sum(0) / count.clamp_min(1)', 'score = masked.sum(0) / count')],
    "M3": [('if quorum is None or quorum >= len(self.models):', 'if quorum is None:')],
    "M4": [(TIER, 'if best_sequence is None and quorum is not None:')],
    "M5": [(INC, '            pass\n')],
    "M5b": [(INC, '            rescued = best_sequence is not None\n'), (SEARCH, SEARCH + '        rescued = False\n'),
            (FLOWN, '        if rescued:\n            self.fallback_reasons["quorum_rescue"] += 1\n' + FLOWN)],
    "M6": [('score = masked.sum(0) / count.clamp_min(1)', 'score = torch.stack(scores).mean(0)')],
    "M14": [(CALL, '            scores, predictions, risks = self._rollout(obs, actions, quorum=quorum)\n')],
}
path, name = Path(sys.argv[1]), sys.argv[2]
text = path.read_text()
for old, new in MUTANTS[name]:
    assert text.count(old) == 1, (name, old)
    text = text.replace(old, new)
path.write_text(text)
print(f"applied {name}")
