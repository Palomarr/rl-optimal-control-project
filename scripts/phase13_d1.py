"""Phase 13 T6: pure distance functions for the D1 hidden-state drift metric."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.stats


def fit_reference(h: np.ndarray, ridge: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(h, dtype=np.float64)
    mu = h.mean(0)
    sigma = np.cov(h, rowvar=False) + ridge * np.eye(h.shape[1])
    return (mu, np.linalg.inv(sigma))


def mahalanobis(h, mu, sigma_inv) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sigma_inv = np.asarray(sigma_inv, dtype=np.float64)
    d = h - mu
    q = np.einsum("ij,jk,ik->i", d, sigma_inv, d)
    return np.sqrt(np.maximum(q, 0.0))


def nn_distance(query, ref, chunk: int = 4096) -> np.ndarray:
    query = np.asarray(query, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    out = np.empty(len(query), dtype=np.float64)
    ref_sq = (ref**2).sum(1)[None]
    for i0 in range(0, len(query), chunk):
        q = query[i0:i0 + chunk]
        d2 = (q**2).sum(1)[:, None] + ref_sq - 2 * q @ ref.T
        np.maximum(d2, 0.0, out=d2)
        out[i0:i0 + chunk] = np.sqrt(d2.min(1))
    return out


def nn_self_distance(ref, chunk: int = 4096) -> np.ndarray:
    ref = np.asarray(ref, dtype=np.float64)
    out = np.empty(len(ref), dtype=np.float64)
    ref_sq = (ref**2).sum(1)[None]
    for i0 in range(0, len(ref), chunk):
        q = ref[i0:i0 + chunk]
        d2 = (q**2).sum(1)[:, None] + ref_sq - 2 * q @ ref.T
        np.maximum(d2, 0.0, out=d2)
        d2[np.arange(len(q)), i0 + np.arange(len(q))] = np.inf
        out[i0:i0 + chunk] = np.sqrt(d2.min(1))
    return out


def normalised_nn(query, ref) -> float:
    return float(np.median(nn_distance(query, ref)) / np.median(nn_self_distance(ref)))


def summarise(h, mu, sigma_inv, ref) -> dict:
    m = mahalanobis(h, mu, sigma_inv)
    return {
        "maha_median": float(np.median(m)),
        "maha_p90": float(np.percentile(m, 90)),
        "nn_norm_median": float(normalised_nn(h, ref)),
    }


def d1_reading(per_seed: dict[str, dict]) -> dict:
    supporting = []
    for seed, stats in per_seed.items():
        ds = [d for d, _ in stats["curve"]]
        gps = [g for _, g in stats["curve"]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho = scipy.stats.spearmanr(ds, gps).statistic
        if stats["final"] > stats["sel"] and not np.isnan(rho) and rho < 0:
            supporting.append(seed)
    supporting.sort()
    return {"supporting": supporting, "reading": "support" if len(supporting) >= 2 else "weakened"}


GRU = "runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt"
DC = ["data/flights-challenge/train", "data/mpc-train-challenge/train"]
R12 = "runs/phase12"
OUT = "runs/phase13/d1.json"
CKPT_RE = r"ckpt-(t\d{3}|final)"


def real_hidden(model, windows, starts, device, horizon=100):
    """Teacher-forced h after each step t in [s, e), e = min(segment_end[s], s + horizon); one array per window."""
    import torch

    burn = windows.burn_in
    ends = np.minimum(windows.segment_end[starts], starts + horizon)
    length = int((ends - starts).max()) + burn
    idx = starts[:, None] - burn + np.arange(length)[None]
    idx = np.minimum(idx, (ends - 1)[:, None])  # padding past e is discarded; the GRU is causal
    fed = torch.as_tensor(windows.fed[idx], device=device)
    act = torch.as_tensor(windows.actions[idx], device=device)
    hs, hidden = [], None
    with torch.inference_mode():
        for k in range(length):
            _, _, hidden = model.step(fed[:, k], act[:, k], hidden)
            hs.append(hidden[0].cpu().numpy())
        hs = np.stack(hs, 1)  # [W, length, 128]
        # check: step-wise final h of window 0 equals forward(...)[2]
        n0 = int(ends[0] - starts[0]) + burn
        h_fwd = model(fed[:1, :n0], act[:1, :n0])[2][0, 0].cpu().numpy()
    if not np.allclose(hs[0, n0 - 1], h_fwd, atol=1e-5):
        raise RuntimeError(f"step-wise h != forward h: max diff {np.abs(hs[0, n0 - 1] - h_fwd).max()}")
    rows = [hs[w, burn:burn + int(ends[w] - starts[w])] for w in range(len(starts))]
    return rows, ends


def imagined_hidden(model, windows, config, calibration, ckpt, kind, starts, device, steps=16):
    """h_next of every env alive before each of `steps` steps (terminal h kept), flying the checkpoint policy."""
    import torch

    from dreamnav.dream import DreamVecEnv
    from dreamnav.policy import load_policy, normalize

    n = len(starts)
    env = DreamVecEnv(model, windows, config, n, calibration, True, 100, 0, device)
    obs = env.reset_to(np.arange(n), starts)
    if kind == "bwm":
        policy, mean, std, clip = load_policy(ckpt / "policy.pt", device)
    else:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        from dreamnav.env import DreamNavEnv

        normalizer = VecNormalize.load(ckpt / "vecnormalize.pkl", DummyVecEnv([lambda: DreamNavEnv(config)]))
        normalizer.training = False
        normalizer.norm_reward = False
        ppo = PPO.load(ckpt / "ppo.zip", device="cpu")
    alive = np.ones(n, dtype=bool)
    out = []
    for _ in range(steps):
        if kind == "bwm":
            with torch.no_grad():
                a = policy(normalize(env.fed, mean, std, clip)).cpu().numpy().astype(np.float32)
        else:
            a = ppo.predict(normalizer.normalize_obs(obs), deterministic=True)[0].astype(np.float32)
        with torch.inference_mode():
            at = torch.as_tensor(a, device=device).reshape(n, 4).clamp(-1.0, 1.0)
            _, _, h_next = model.step(env.fed, at, env.hidden)
            h_next = h_next[0].cpu().numpy()
        out.append(h_next[alive])
        obs, _, done, _ = env.step(a)
        keep = ~done
        h_env = env.hidden[0].cpu().numpy()
        if not np.allclose(h_next[keep], h_env[keep], atol=1e-6):
            raise RuntimeError(f"{ckpt}: h_next != env.hidden, max diff {np.abs(h_next[keep] - h_env[keep]).max()}")
        alive &= keep
    return np.concatenate(out)


def main():
    import json
    import re
    import resource
    import sys
    from pathlib import Path

    import torch

    from dreamnav.config import EnvConfig
    from dreamnav.dream import StartWindows
    from dreamnav.model import checkpoint_calibration, load_world_model

    sys.path.insert(0, str(Path(__file__).parent))
    from phase13_score import load_c_curves

    if Path(OUT).exists():
        print(f"REFUSED: {OUT} exists", file=sys.stderr)
        return 3
    device = "cuda"
    model, checkpoint = load_world_model(GRU, device)
    calibration = checkpoint_calibration(checkpoint)[:2]
    windows = StartWindows(DC, subgoal=True)
    starts = np.random.default_rng(0).choice(windows.starts, 2000, replace=False)
    episodes = np.unique(windows.episode[starts])  # globally unique across directories
    perm = np.random.default_rng(13).permutation(episodes)
    fit_eps = set(perm[: len(perm) // 2].tolist())
    rows, ends = real_hidden(model, windows, starts, device)
    in_fit = np.array([e in fit_eps for e in windows.episode[starts]])
    h_fit = np.concatenate([r for r, f in zip(rows, in_fit) if f]).astype(np.float64)
    h_held = np.concatenate([r for r, f in zip(rows, in_fit) if not f]).astype(np.float64)
    print(f"windows fit {in_fit.sum()} held {(~in_fit).sum()}; h fit {len(h_fit)} held {len(h_held)}", flush=True)
    mu, sigma_inv = fit_reference(h_fit)
    self_median = float(np.median(nn_self_distance(h_held, chunk=1024)))

    def metrics(h):
        m = mahalanobis(h, mu, sigma_inv)
        return {"maha_median": float(np.median(m)), "maha_p90": float(np.percentile(m, 90)),
                "nn_norm_median": float(np.median(nn_distance(h, h_held, chunk=1024)) / self_median)}

    m_fit, m_held = mahalanobis(h_fit, mu, sigma_inv), mahalanobis(h_held, mu, sigma_inv)
    noisy = h_held + np.random.default_rng(14).normal(size=h_held.shape) * h_held.std(0)
    known = {"fit_maha_median": float(np.median(m_fit)), "held_maha_median": float(np.median(m_held)),
             "noisy_maha_median": float(np.median(mahalanobis(noisy, mu, sigma_inv)))}
    known["good"] = bool(abs(known["held_maha_median"] / known["fit_maha_median"] - 1) <= 0.2)
    known["bad"] = bool(known["noisy_maha_median"] >= 1.5 * known["held_maha_median"])
    print(f"known-good/bad {known}", flush=True)
    if not (known["good"] and known["bad"]):
        raise RuntimeError(f"known-good/bad check failed: {known}")
    reference = {"held": {"maha_median": known["held_maha_median"], "maha_p90": float(np.percentile(m_held, 90)),
                          "nn_norm_median": 1.0},
                 "fit_vs_held": metrics(h_fit), "n_fit": len(h_fit), "n_held": len(h_held),
                 "nn_self_median": self_median}

    held_t = np.concatenate([np.arange(s, e) for s, e, f in zip(starts, ends, in_fit) if not f])
    pool = np.unique(held_t[np.isin(held_t, windows.starts)])
    imag_starts = np.random.default_rng(2).choice(pool, 1024, replace=False)

    curves = load_c_curves(Path(R12))
    selection = json.loads(Path("runs/phase13/selection.json").read_text())["runs"]
    runs, gp = {}, {}
    checked = False
    for kind in ("bwm", "pwm"):
        for seed in range(3):
            run = f"{kind}-s{seed}"
            gp[run] = {p["ckpt"]: p["gp"] for p in curves[run]}
            runs[run] = {}
            for ckpt in sorted(p for p in (Path(R12) / "train" / run).iterdir() if re.fullmatch(CKPT_RE, p.name)):
                config = EnvConfig(**json.loads((ckpt / "training.json").read_text())["env_config"])
                h = imagined_hidden(model, windows, config, calibration, ckpt, kind, imag_starts, device)
                runs[run][ckpt.name] = {**metrics(h.astype(np.float64)), "n": len(h)}
                if not checked:  # metrics() must equal the tested summarise()
                    ref_sum = summarise(h, mu, sigma_inv, h_held)
                    if not all(np.isclose(ref_sum[k], runs[run][ckpt.name][k]) for k in ref_sum):
                        raise RuntimeError(f"metrics != summarise: {ref_sum} vs {runs[run][ckpt.name]}")
                    checked = True
                print(run, ckpt.name, runs[run][ckpt.name], flush=True)

    readings = {}
    for metric in ("maha_median", "nn_norm_median"):
        readings[metric] = {}
        for kind in ("bwm", "pwm"):
            per_seed = {}
            for seed in range(3):
                run = f"{kind}-s{seed}"
                pts = runs[run]
                per_seed[str(seed)] = {"final": pts["ckpt-final"][metric], "sel": pts[selection[run]["ckpt"]][metric],
                                       "curve": [(pts[c][metric], gp[run][c]) for c in sorted(pts) if c in gp[run]]}
            readings[metric][kind] = {**d1_reading(per_seed), "per_seed": per_seed}
    peak = {"rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            "gpu_gb": torch.cuda.max_memory_allocated() / 2**30}
    body = {"gru": GRU, "data": DC, "seeds": {"windows": 0, "split": 13, "imag_starts": 2, "noise": 14},
            "known_good_bad": known, "reference": reference, "runs": runs,
            "selected": {r: selection[r]["ckpt"] for r in runs}, "reading_metric": "maha_median",
            "readings": readings, "peak": peak}
    Path(OUT).write_text(json.dumps(body, indent=1))
    print(json.dumps({k: {m: v["reading"] for m, v in r.items()} for k, r in readings.items()}), peak, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
