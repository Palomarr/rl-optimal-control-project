"""t2_mutants.py PLANNER NAME: apply T2 mutant NAME to the given planner.py copy in place (scratch only)."""
import sys
from pathlib import Path

G = '"goal_jump": ~((prediction[:, 41:44] - obs[:, 41:44]).norm(dim=-1) < .6)'
SP = '"speed": ~(prediction[:, 32:35].norm(dim=-1) < 4)'
LL = '"lidar_low": ~(prediction[:, :32].min(-1).values > -.25)'
LH = '"lidar_high": ~(prediction[:, :32].max(-1).values < cfg.lidar_range + .5)'
MUTANTS = {
    "M7": [("newly = valid & ~(finite & plausible)", "newly = ~(finite & plausible)")],
    "M8": [("bool(newly[1])", "bool(newly[0])")],
    "M9g-in": [(G, G.replace("< .6", "< .5"))], "M9g-out": [(G, G.replace("< .6", "< .7"))],
    "M9s-in": [(SP, SP.replace("< 4)", "< 3.8)"))], "M9s-out": [(SP, SP.replace("< 4)", "< 4.2)"))],
    "M9ll-in": [(LL, LL.replace("-.25", "-.15"))], "M9ll-out": [(LL, LL.replace("-.25", "-.35"))],
    "M9lh-in": [(LH, LH.replace("+ .5", "+ .3"))], "M9lh-out": [(LH, LH.replace("+ .5", "+ .7"))],
    "M9i": [('"nonfinite": ~finite', '"nonfinite": ~torch.isfinite(prediction).all(-1)')],
    "M13": [("validity_row(self.act_calls - 1, stats)", "validity_row(self.act_calls, stats)")],
    "M15": [("self._search(obs, quorum=quorum)", "self._search(obs, quorum=quorum, stats=stats)")],
}
path, name = Path(sys.argv[1]), sys.argv[2]
text = path.read_text()
for old, new in MUTANTS[name]:
    assert text.count(old) == 1, (name, old)
    text = text.replace(old, new)
path.write_text(text)
