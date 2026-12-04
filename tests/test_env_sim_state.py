import numpy as np

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv

LAYOUT = 700501
# Gentle actions: with uniform(-1, 1) the attitude loop saturates (torque clip) and masks last_rpy and the integrals.
ACTIONS = (0.3 * np.random.default_rng(3).uniform(-1, 1, (60, 4))).astype(np.float32)
# PyBullet's resetBase* calls perturb its cached fixed-link velocities, so a restored replay cannot match the
# uninterrupted run exactly (scripts/p12r/t6_drift.py, takeovers.md T6). Bound = 10x the worst drift measured
# over the first 4 nav steps on 4 states: pos 4.9e-4 m, vel 7.4e-3 m/s, ang vel 0.19 rad/s.
BOUND_STEPS = 4
BOUND = {"pos": (slice(0, 3), 4.9e-3), "vel": (slice(10, 13), 7.4e-2), "ang_vel": (slice(13, 16), 1.9)}


def fly(env, actions):
    out = []
    for a in actions:
        obs, r, term, trunc, _ = env.step(a)
        out.append(np.concatenate([env._state()[:16], obs, [r]]))
        if term or trunc:
            break
    return np.array(out)


def saved_and_uninterrupted():
    a = DreamNavEnv(EnvConfig(scenario="challenge")); a.reset(options={"layout_seed": LAYOUT})
    fly(a, ACTIONS[:20]); s = a.get_sim_state(); want = fly(a, ACTIONS[20:])
    a.close()
    return s, want


def restored(s, keep=None):
    b = DreamNavEnv(EnvConfig(scenario="challenge")); b.reset(options={"layout_seed": LAYOUT})
    b.set_sim_state(s, keep=keep); got = fly(b, ACTIONS[20:])
    b.close()
    return got


def test_two_restores_replay_bit_identically():
    s, _ = saved_and_uninterrupted()
    g1, g2 = restored(s), restored(s)
    assert g1.shape == g2.shape == (40, 61) and np.abs(g1 - g2).max() <= 1e-9


def test_restored_tracks_uninterrupted_within_drift_bound():
    s, want = saved_and_uninterrupted()
    got = restored(s)
    for name, (cols, tol) in BOUND.items():
        err = np.abs(got[:BOUND_STEPS, cols] - want[:BOUND_STEPS, cols]).max()
        assert err <= tol, (name, err, tol)


def test_dropping_last_rpy_diverges():
    s, _ = saved_and_uninterrupted()
    full, dropped = restored(s), restored(s, keep={"last_rpy"})
    n = min(len(full), len(dropped))
    assert np.abs(full[:n] - dropped[:n]).max() > 1e-6


def test_layout_mismatch_raises():
    a = DreamNavEnv(EnvConfig(scenario="challenge")); a.reset(options={"layout_seed": LAYOUT})
    s = a.get_sim_state(); a.reset(options={"layout_seed": LAYOUT + 1})
    try:
        a.set_sim_state(s)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    a.close()


def test_get_after_set_returns_the_saved_state():
    s, _ = saved_and_uninterrupted()
    b = DreamNavEnv(EnvConfig(scenario="challenge")); b.reset(options={"layout_seed": LAYOUT})
    b.set_sim_state(s); r = b.get_sim_state(); b.close()
    assert r.keys() == s.keys()
    for k in s:  # pos/quat pass through pybullet resets: 1e-12 covers their ~1e-17 rounding
        assert np.allclose(np.asarray(r[k], float), np.asarray(s[k], float), rtol=0, atol=1e-12), k
