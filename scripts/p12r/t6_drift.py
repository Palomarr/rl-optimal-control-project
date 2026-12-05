"""T6 finding: drift of a set_sim_state restore against the uninterrupted PyBullet run, per nav step."""
import numpy as np

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv

LAYOUT = 700501
H = 32
rng = np.random.default_rng(3)
RAND = rng.uniform(-1, 1, (80, 4)).astype(np.float32)
FAST = np.tile(np.array([1, 0, 0, 0], np.float32), (80, 1))
CASES = {"rand@10": (RAND, 10), "rand@20": (RAND, 20), "rand@30": (RAND, 30), "fast@5": (FAST, 5)}
import sys

if len(sys.argv) > 1:
    CASES = {k: v for k, v in CASES.items() if k in sys.argv[1:]}


def mk():
    e = DreamNavEnv(EnvConfig(scenario="challenge"))
    e.reset(options={"layout_seed": LAYOUT})
    return e


def roll(e, acts):
    out = []
    for a in acts:
        _, _, term, trunc, _ = e.step(a)
        out.append(e._state()[:16].copy())
        if term or trunc:
            break
    return np.array(out)


for name, (acts, k) in CASES.items():
    a = mk(); roll(a, acts[:k]); s = a.get_sim_state()
    speed = float(np.linalg.norm(s["vel"])); want = roll(a, acts[k:k + H])
    b = mk(); b.set_sim_state(s); got = roll(b, acts[k:k + H])
    n = min(len(want), len(got)); d = np.abs(got[:n] - want[:n])
    pos, vel, w = d[:, 0:3].max(1), d[:, 10:13].max(1), d[:, 13:16].max(1)
    pick = [i for i in (0, 1, 3, 7, 15, 31) if i < n]
    print(f"{name} |v|={speed:.2f} len={n}/{len(want)}")
    for lab, arr in (("pos", pos), ("vel", vel), ("angvel", w)):
        print(f"  {lab:6s} " + " ".join(f"s{i + 1}={arr[i]:.1e}" for i in pick) + f" max={arr.max():.1e}")
    a.close(); b.close()
