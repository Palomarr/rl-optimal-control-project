"""Diagnostic: E5 collision-group mismatches (logged collision rows + collision_steps stratum), phase 12r T15."""
import numpy as np
import torch

from dreamnav.config import EnvConfig
from dreamnav.gpusim import gate
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.reference import env_state_row, load_log
from dreamnav.gpusim.strata import PID_KINDS, strata_states

log = load_log("runs/phase12r/gate-ref/log.npz")
cfg = EnvConfig(scenario="challenge")
coll = np.nonzero(np.asarray(log["collision"], bool))[0]
rep = gate.replica_rows([env_state_row(log, int(i)) for i in coll], log["action"][coll], log["layout_id"][coll],
                        cfg, torch.float64, "cpu")
ref = {k: np.asarray(log[k][coll]) for k in ("collision", "terminated", "success", "aviary_steps")}
rows = [("log", int(i), {k: ref[k][j] for k in ref}, {k: rep[k][j] for k in rep}, log["next_pos"][i])
        for j, i in enumerate(coll)]
pool = build_pool(sorted({int(x) for x in log["layout_id"]}))
cs = strata_states("collision_steps", 500, 0 + len(PID_KINDS) + 1, pool)  # = gate main default seed/order
bul = gate.bullet_rows(cs, cfg)
n = len(cs["layout_id"])
rs = gate.replica_rows([(gate.strata_env_state(cs, i), None, 0.0) for i in range(n)], cs["action"], cs["layout_id"],
                       cfg, torch.float64, "cpu")
rows += [("strat", i, {k: bul[k][i] for k in ("collision", "terminated", "success", "aviary_steps")},
          {k: rs[k][i] for k in rs}, bul["next_pos"][i]) for i in range(n)]
print("n rows", len(rows), "(log", len(coll), "strata", n, ")")
for src, i, r, g, bpos in rows:
    bad_flag = any(bool(r[k]) != bool(g[k]) for k in ("collision", "terminated", "success"))
    exp = r["aviary_steps"] - 1 if r["collision"] else -1
    if bad_flag or g["collision_iter"] != exp:
        print(f"{src} row {i}: bullet coll={bool(r['collision'])} succ={bool(r['success'])} aviary_steps={r['aviary_steps']}"
              f" | replica coll={bool(g['collision'])} succ={bool(g['success'])} iter={g['collision_iter']}"
              f" | bullet pos {np.round(bpos, 4)} replica pos {np.round(g['pos'], 4)}")
