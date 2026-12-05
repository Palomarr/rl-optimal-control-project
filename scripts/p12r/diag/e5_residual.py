"""Diagnostic: per-row E5 free-group reward residual with reward-term breakdown (phase 12r T15)."""
import numpy as np
import torch

from dreamnav.config import EnvConfig
from dreamnav.gpusim import gate
from dreamnav.gpusim.reference import env_state_row, load_log

log = load_log("runs/phase12r/gate-ref/log.npz")
cfg = EnvConfig(scenario="challenge")
coll = np.asarray(log["collision"], bool)
free_all = np.nonzero(~coll)[0]
free = np.sort(np.random.default_rng(0).choice(free_all, size=1000, replace=False))
rep = gate.replica_rows([env_state_row(log, int(i)) for i in free], log["action"][free], log["layout_id"][free],
                        cfg, torch.float64, "cpu")
ref_obs = np.asarray(log["next_obs"][free], np.float64)
c_ref = np.maximum(0, .3 - ref_obs[:, :32].min(1)); c_rep = np.maximum(0, .3 - rep["obs"][:, :32].min(1))
dr = np.asarray(log["reward"][free], np.float64) - rep["reward"]
res = dr - .1 * (c_ref - c_rep)
print("keys:", sorted(log.keys()))
order = np.argsort(-np.abs(res))
print("n |res|>1e-5:", int((np.abs(res) > 1e-5).sum()), " >1e-6:", int((np.abs(res) > 1e-6).sum()))
for j in order[:12]:
    i = free[j]
    pa = np.asarray(log["previous_action"][i], np.float64); a = np.asarray(log["action"][i], np.float64)
    print(f"row {i} res {res[j]:+.3e} dr {dr[j]:+.3e} cref {c_ref[j]:.4f} crep {c_rep[j]:.4f} "
          f"gi {log['goal_index'][i]}->{log['next_goal_index'][i]} steps {log['steps'][i]} "
          f"smooth64 {((a-pa)**2).sum():.4f} amax|a| {np.abs(a).max():.3f} r {log['reward'][i]:.5f} rep {rep['reward'][j]:.5f}")
fixed = gate.reward_residual(log["reward"][free], rep["reward"], ref_obs[:, :32], rep["obs"][:, :32])
print("corrected max|residual|:", float(np.abs(fixed).max()), "rows>1e-5:", int((np.abs(fixed) > 1e-5).sum()))
