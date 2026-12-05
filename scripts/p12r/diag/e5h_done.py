"""T15 diag: fp32 E5H pos h8 = 6.64 m. Re-run gate.e5h's loop (test half, fp32) and, per start, record replica
done flags (collision/success/truncated) and pre-reset position error, to see whether a replica-only termination
plus autoreset explains the outlier. Usage: python scripts/p12r/diag/e5h_done.py [float32|float64]"""
import sys

import numpy as np
import torch

from dreamnav.config import EnvConfig
from dreamnav.gpusim import gate as G
from dreamnav.gpusim.reference import env_state_row

dtype = getattr(torch, sys.argv[1] if len(sys.argv) > 1 else "float32")
G.SPLIT = "test"
log = np.load("runs/phase12r/gate-ref/log.npz")
horizon = 8
episode = np.asarray(log["episode"])
done = np.asarray(log["terminated"], dtype=bool) | np.asarray(log["truncated"], dtype=bool)
n = len(episode)
starts = [k for k in range(n - horizon + 1)
          if (episode[k:k + horizon] == episode[k]).all() and not done[k:k + horizon].any()]
starts = [starts[i] for i in G._half(len(starts), "e5h")]
ks = np.asarray(starts, dtype=np.int64)
print("split", G.SPLIT, "n starts", len(ks))
config = EnvConfig(scenario="challenge")
pool = G.build_pool(sorted({int(x) for x in np.asarray(log["layout_id"])[ks]}))
sim = G.GpuSim(pool, n_envs=len(ks), device="cuda" if torch.cuda.is_available() else "cpu", dtype=dtype,
               config=config)
for j, k in enumerate(ks):
    sim.from_env_state(j, *env_state_row(log, int(k)))
ever_done = np.zeros(len(ks), dtype=bool)
for h in range(1, horizon + 1):
    _, _, _, term, trunc, info = sim.step(torch.as_tensor(np.asarray(log["action"][ks + h - 1]), dtype=torch.float32))
    r = ks + h - 1
    post = np.abs(G._np(sim.rigid.pos) - log["next_pos"][r]).max(-1)
    pre = np.abs(G._np(info["position"]) - log["next_pos"][r]).max(-1)
    d = (term | trunc).cpu().numpy().astype(bool)
    newly = d & ~ever_done
    ever_done |= d
    print(f"h{h}: post-reset max {post.max():.4g}  pre-reset max {pre.max():.4g}  "
          f"pre-reset max on never-done rows {pre[~ever_done].max() if (~ever_done).any() else 0:.4g}  "
          f"replica done now {int(d.sum())}")
    for j in np.flatnonzero(newly):
        k = int(ks[j])
        cc = G._np(info["contact_clearance"])[j]
        dist = float(np.linalg.norm(G._np(info["model_next_obs"][j, 41:44])))
        print(f"  goal distance {dist:.6g}  minus goal_radius {config.goal_radius} = {dist - config.goal_radius:.4g}")
        print(f"  start row {k} (episode {int(episode[k])}, layout {int(log['layout_id'][k])}) h{h}: "
              f"collision {bool(info['collision'][j])} success {bool(info['success'][j])} "
              f"trunc {bool(trunc[j])} reached {bool(info['reached'][j])} "
              f"pre-reset pos err {pre[j]:.3g} min contact clearance {cc.min():.4g} "
              f"bullet next collision {bool(log['collision'][r[j]]) if 'collision' in log.files else 'n/a'}")
