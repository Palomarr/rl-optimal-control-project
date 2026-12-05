"""Phase 12r T11b: A1 throughput pre-check (spec §11 A1, A6, A7).

GpuSim env-steps/s vs an untrained W1 network's forward rate, both at n_envs rows per call.
Prints one JSON line. Usage: python scripts/p12r/a1_precheck.py --hidden 2048 [--n-envs 4096] [--device cuda]
"""

import argparse
import json
import statistics
import time

import torch
from torch import nn

from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.sim import GpuSim

WARMUP, ITERS, REPEATS, N_ACTIONS = 20, 200, 3, 220


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time(fn, device):
    for i in range(WARMUP):
        fn(i)
    _sync(device)
    out = []
    for _ in range(REPEATS):
        _sync(device)
        t0 = time.perf_counter()
        for i in range(ITERS):
            fn(i)
        _sync(device)
        out.append(time.perf_counter() - t0)
    return out


def sim_rate(n_envs, device):
    sim = GpuSim(build_pool(range(600000, 600256)), n_envs=n_envs, device=device, dtype=torch.float32, seed=0)
    sim.reset()
    gen = torch.Generator(device).manual_seed(0)
    actions = torch.rand(N_ACTIONS, n_envs, 4, generator=gen, device=device) * 2 - 1
    secs = _time(lambda i: sim.step(actions[i % N_ACTIONS]), device)
    return n_envs * ITERS / statistics.median(secs), secs


def model_rate(hidden, n_envs, device):
    layers, width = [], 20
    for _ in range(3):
        layers += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU()]
        width = hidden
    net = nn.Sequential(*layers, nn.Linear(width, 11)).to(device)
    x = torch.randn(n_envs, 20, device=device)

    def fwd(_i):
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            net(x)

    secs = _time(fwd, device)
    return n_envs * ITERS / statistics.median(secs), secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--n-envs", type=int, default=4096)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-sim", action="store_true", help="model side only (self-check ordering)")
    a = ap.parse_args()
    device = torch.device(a.device)
    sim_tps, sim_s = (None, []) if a.skip_sim else sim_rate(a.n_envs, device)
    model_tps, model_s = model_rate(a.hidden, a.n_envs, device)
    print(json.dumps({
        "hidden": a.hidden, "n_envs": a.n_envs,
        "sim_tps": sim_tps, "model_tps": model_tps,
        "ratio": None if sim_tps is None else model_tps / sim_tps,
        "repeats_s": {"sim": sim_s, "model": model_s},
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
    }))


if __name__ == "__main__":
    main()
