"""Phase 12r T15 reference flights: P-sim s0 final on GATE_SPAN in PyBullet, logged with fly_and_log.

Flies the span in --workers processes (contiguous chunks, in order) and writes runs/phase12r/gate-ref/log.npz with
episode renumbered globally, so the result equals one fly_and_log call over the whole span.

    python scripts/p12r/gate_ref.py [--workers 8]
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from dreamnav.config import EnvConfig
from dreamnav.gpusim.reference import fly_and_log, ppo_policy_fn, save_log
from dreamnav.gpusim.spans import GATE_SPAN

OUT = Path("runs/phase12r/gate-ref")
CKPT = "runs/phase12/train/psim-s0/ckpt-final"


def _chunk(ids):
    return fly_and_log(ppo_policy_fn(CKPT), ids, EnvConfig(scenario="challenge"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    ids = list(range(*GATE_SPAN))
    chunks = [c.tolist() for c in np.array_split(ids, a.workers)]
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as p:
        logs = p.map(_chunk, chunks)
    offset = 0
    for lg, c in zip(logs, chunks):
        lg["episode"] = lg["episode"] + offset
        offset += len(c)
    log = {k: np.concatenate([lg[k] for lg in logs]) for k in logs[0]}
    OUT.mkdir(parents=True, exist_ok=True)
    save_log(OUT / "log.npz", log)
    ep_end = log["terminated"] | log["truncated"]
    print(f"rows {len(log['t'])} episodes {int(ep_end.sum())} success {int(log['success'][ep_end].sum())} "
          f"collision_rows {int(log['collision'].sum())} secs {time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
