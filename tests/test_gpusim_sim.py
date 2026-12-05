"""Phase 12r T11: GpuSim batched env step vs DreamNavEnv (tests written by Claude; plan-part1.md T11).

PyBullet applies the LINK_FRAME prop forces with the links' cached world transform, which is the pose at the
start of the previous physics substep (T11 finding; dynamics.motor_wrench force_quat). The env exposes it as
getLinkState(drone, 4)[1]; env_state() logs it next to get_sim_state(). With it, one env step from an env state
is exact to roundoff. The closed loop amplifies roundoff ~5-8x per env step (a 1e-13 velocity perturbation of
the sim itself reaches 1e-6 m within ~12 steps), so the episode tests re-sync the sim to the env state before
every step (E5: one env step from logged pre-step states) and run free (no re-sync) only for FREE_STEPS steps.
"""
import math

import numpy as np
import pybullet as p
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv
from dreamnav.gpusim import geometry
from dreamnav.gpusim.dynamics import RigidState, gpusim_precision, physics_step
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.pid import PIDState, compute_control
from dreamnav.gpusim.rotations import bullet_euler_from_quat
from dreamnav.gpusim.sim import GpuSim
from dreamnav.gpusim.spans import FIXTURE_SPAN
from dreamnav.route_subgoals import SubgoalObservation

E3_TIER2 = 0.05  # lidar bound until T8's pilot freezes E3
FREE_STEPS = 5  # free-running steps before roundoff amplification nears the 1e-5 state-channel bound
LAYOUT = 700510  # W = 2.7818; the +y wall's inner face is at y = W - 0.06
F64 = torch.float64
CFG = EnvConfig(scenario="challenge")


def assert_e5_step(env_obs, sim_obs, env_r, sim_r):  # spec rev 5
    env_obs, sim_obs = np.asarray(env_obs, dtype=np.float64), np.asarray(sim_obs, dtype=np.float64)
    assert np.abs(env_obs[32:44] - sim_obs[32:44]).max() < 1e-5
    assert np.abs(env_obs[0:32] - sim_obs[0:32]).max() < E3_TIER2
    c_env = max(0.0, 0.3 - env_obs[0:32].min())
    c_sim = max(0.0, 0.3 - sim_obs[0:32].min())
    # r = ... - 0.1 c, so the residual without the clearance term is (r + 0.1 c)
    assert abs((env_r + 0.1 * c_env) - (sim_r + 0.1 * c_sim)) <= 1e-5


def env_state(env):
    s = env.get_sim_state()
    s["force_quat"] = np.array(p.getLinkState(env.drone, 4, physicsClientId=env.client)[1], dtype=np.float64)
    return s


def make_env(layout=LAYOUT, subgoal=False):
    env = DreamNavEnv(EnvConfig(scenario="challenge"))
    if subgoal:
        env = SubgoalObservation(env)
    obs, info = env.reset(options={"layout_seed": layout})
    return env, obs, info


def make_sim(n=1, ids=(LAYOUT,), **kw):
    return GpuSim(build_pool(list(ids), workers=1), n, "cpu", **kw)


def synthetic(env, **fields):
    """env.get_sim_state() after reset, with some fields replaced (numpy float64)."""
    s = env.unwrapped.get_sim_state()
    for k, v in fields.items():
        s[k] = np.asarray(v, dtype=np.float64) if isinstance(v, (list, tuple)) else v
    return s


def yaw_quat(yaw):
    return [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def t1(a):
    return torch.from_numpy(np.asarray(a, dtype=np.float32))[None]


def test_force_frame_is_previous_substep_pose():
    env, _, _ = make_env()
    d, c = env.drone, env.client
    rng = np.random.default_rng(0)

    def read():
        pos, q = p.getBasePositionAndOrientation(d, physicsClientId=c)
        v, w = p.getBaseVelocity(d, physicsClientId=c)
        return RigidState(*(torch.tensor(np.asarray(x, dtype=np.float64))[None] for x in (pos, q, v, w)))

    prev = read().quat
    worst_lag = worst_plain = 0.0
    for _ in range(40):
        rpm = np.array([15494.0, 14635.0, 15494.0, 12916.0]) + rng.uniform(-800, 800, 4)
        s0 = read()
        cached = torch.tensor(p.getLinkState(d, 4, physicsClientId=c)[1], dtype=F64)[None]
        assert torch.equal(cached, prev)
        lag = physics_step(s0, torch.tensor(rpm)[None], force_quat=prev)
        plain = physics_step(s0, torch.tensor(rpm)[None])
        env.aviary._physics(rpm, 0)
        p.stepSimulation(physicsClientId=c)
        s1 = read()
        worst_lag = max(worst_lag, float((lag.ang_vel - s1.ang_vel).abs().max()), float((lag.vel - s1.vel).abs().max()))
        worst_plain = max(worst_plain, float((plain.ang_vel - s1.ang_vel).abs().max()))
        prev = s0.quat
    env.close()
    assert worst_lag < 1e-8
    assert worst_plain > 1e-5  # known-bad: the current pose as force frame is visibly wrong


def test_sim_matches_env_one_episode():
    env, _, _ = make_env()
    sim = make_sim()
    sim.reset(torch.tensor([0]))
    free = make_sim()
    free.reset(torch.tensor([0]))
    actions = np.random.default_rng(5).uniform(-1, 1, (40, 4)).astype(np.float32)
    for t, a in enumerate(actions):
        sim.from_env_state(0, env_state(env), None, 0.0)
        obs, r, term, trunc, info = env.step(a)
        _, _, sr, st, str_, si = sim.step(t1(a))
        assert np.abs(info["position"] - si["position"][0].numpy()).max() < 1e-6
        assert_e5_step(obs, si["terminal_obs"][0].numpy(), r, float(sr[0]))
        assert (term, trunc) == (bool(st[0]), bool(str_[0]))
        if t < FREE_STEPS:
            _, _, fr, _, _, fi = free.step(t1(a))
            assert np.abs(info["position"] - fi["position"][0].numpy()).max() < 1e-6
            assert_e5_step(obs, fi["terminal_obs"][0].numpy(), r, float(fr[0]))
        if term or trunc:
            break
    env.close()


# gap 0.16 m at 1.5 m/s: the contact threshold is crossed in substep 4 of control iteration 4, so a contact check
# on the post-substep-4 pose would flag iteration 3 (sim-side scan 0.158-0.162 m)
@pytest.mark.parametrize("speed,gap", [(0.5, 0.15), (1.5, 0.16)])
def test_sim_wall_entry_matches_env(speed, gap):
    env, _, _ = make_env()
    W = float(env.room[1])
    y = W - 0.06 - gap
    s = synthetic(env, pos=[1.0, y, 1.5], quat=yaw_quat(math.pi / 2), vel=[0.0, speed, 0.0],
                  ang_vel=[0.0, 0.0, 0.0], last_rpy=[0.0, 0.0, math.pi / 2], yaw_target=math.pi / 2)
    env.set_sim_state(s)
    sim = make_sim()
    sim.reset(torch.tensor([0]))
    sim.from_env_state(0, s, None, 0.0)
    calls = []
    inner = env.aviary.step

    def counted(*args, **kwargs):
        calls.append(1)
        return inner(*args, **kwargs)

    env.aviary.step = counted
    a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for t in range(10):
        calls.clear()
        _obs, _r, _term, _trunc, info = env.step(a)
        _, _, _sr, _st, _, si = sim.step(t1(a))
        assert info["collision"] == bool(si["collision"][0]), t
        if info["collision"]:
            assert int(si["collision_iter"][0]) == len(calls) - 1
            break
        assert len(calls) == 6 and int(si["collision_iter"][0]) == -1
        # rev 3 bound: T6 restore drift (the sim gets set_sim_state's refreshed link cache, so it is far tighter)
        assert np.abs(info["position"] - si["position"][0].numpy()).max() < 4.9e-3
    else:
        raise AssertionError("no collision within 10 steps")
    env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_sim_bit_equal_under_training_precision():
    pool = build_pool(range(*FIXTURE_SPAN), workers=2)
    sim = GpuSim(pool, 64, "cuda", dtype=torch.float32, seed=3)
    sim.reset()
    start = sim.get_state()
    actions = torch.rand(20, 64, 4, generator=torch.Generator().manual_seed(1)) * 2 - 1

    def run():
        sim.set_state(start)
        out = []
        for a in actions:
            obs, pobs, r, _, _, info = sim.step(a.cuda())
            out += [obs, pobs, r, info["position"]]
        lid = geometry.lidar_ranges(sim.rigid.pos, sim.rigid.quat, sim.box_c[sim.layout_index],
                                    sim.box_h[sim.layout_index], sim.pool.box_mask[sim.layout_index])
        return out, lid

    ref, _ = run()  # default global flags, no autocast
    saved = (torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision)
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            got, _ = run()
            pos, quat = sim.rigid.pos, sim.rigid.quat
            box = (sim.box_c[sim.layout_index], sim.box_h[sim.layout_index], sim.pool.box_mask[sim.layout_index])
            raw = geometry.lidar_ranges(pos, quat, *box)  # known-bad: no gpusim_precision()
        with gpusim_precision():
            pinned = geometry.lidar_ranges(pos, quat, *box)
    finally:
        torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision = saved
    assert all(torch.equal(x, y) for x, y in zip(ref, got))
    assert not torch.equal(raw.float(), pinned)


def one_control_iteration(row, sim0, action):
    """Reference: one control iteration (6 -> 1) of row `row` of a GpuSim state, from the primitives."""
    with gpusim_precision():
        s = sim0
        a32 = action.to(torch.float32).clamp(-1, 1)
        a = a32.to(F64)
        local = a[:, :3] * torch.tensor([0.8, 0.8, 0.4], dtype=F64)
        rig = RigidState(s["pos"][row:row + 1], s["quat"][row:row + 1], s["vel"][row:row + 1],
                         s["ang_vel"][row:row + 1])
        yaw = bullet_euler_from_quat(rig.quat)[:, 2]
        c, sn = torch.cos(yaw), torch.sin(yaw)
        vel = torch.stack([c * local[:, 0] - sn * local[:, 1], sn * local[:, 0] + c * local[:, 1], local[:, 2]], -1)
        yt = s["yaw_target"][row:row + 1] + a[:, 3] * 0.6 / 60
        yt = torch.remainder(yt + math.pi, 2 * math.pi) - math.pi
        pid = PIDState(s["last_rpy"][row:row + 1], s["integral_rpy_e"][row:row + 1], s["integral_pos_e"][row:row + 1])
        rpm, _ = compute_control(pid, rig.pos, rig.quat, rig.vel, vel, yt, (a32[:, 3] * 0.6).to(F64))
        fq = s["force_quat"][row:row + 1]
        for _ in range(4):
            rig, fq = physics_step(rig, rpm, force_quat=fq), rig.quat
        return rig.pos


def test_sim_masked_break_freezes_collided_env():
    env, _, _ = make_env()
    W = float(env.room[1])
    wall = synthetic(env, pos=[1.0, W - 0.06 - 0.06 - 0.001, 1.5], quat=yaw_quat(math.pi / 2),
                     vel=[0.0, 0.5, 0.0], last_rpy=[0.0, 0.0, math.pi / 2], yaw_target=math.pi / 2)
    free = synthetic(env, pos=[1.0, 0.5, 1.5])
    env.close()
    sim = make_sim(n=2)
    sim.reset(torch.tensor([0, 0]))
    sim.from_env_state(0, wall, None, 0.0)
    sim.from_env_state(1, free, None, 0.0)
    start = sim.get_state()
    solo = make_sim(n=1)
    solo.reset(torch.tensor([0]))
    solo.from_env_state(0, free, None, 0.0)
    action = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.3, -0.2, 0.1, 0.5]])
    _, _, _, term, _, info = sim.step(action)
    _, _, _, _, _, solo_info = solo.step(action[1:])
    assert bool(info["collision"][0]) and bool(term[0]) and int(info["collision_iter"][0]) == 0
    assert torch.equal(info["position"][0:1], one_control_iteration(0, start, action[0:1]))
    assert not bool(info["collision"][1])
    assert torch.equal(info["position"][1], solo_info["position"][0])


def test_sim_yaw_wrap_matches_env():
    env, _, _ = make_env()
    sim = make_sim()
    sim.reset(torch.tensor([0]))
    a = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    crossed = False
    for t in range(60):
        sim.from_env_state(0, env_state(env), None, 0.0)
        before = env.yaw_target
        obs, r, term, _trunc, info = env.step(a)
        _, _, sr, st, _, si = sim.step(t1(a))
        crossed = crossed or env.yaw_target < before
        assert np.abs(info["position"] - si["position"][0].numpy()).max() < 1e-6
        assert_e5_step(obs, si["terminal_obs"][0].numpy(), r, float(sr[0]))
        assert abs(env.yaw_target - float(sim.yaw_target[0])) < 1e-9
        assert term == bool(st[0])
    env.close()
    assert crossed


def test_sim_success_step_matches_env():
    env, _, _ = make_env(subgoal=True)
    base = env.unwrapped
    goal = base.goals[2]
    s = synthetic(env, pos=list(goal - np.array([0.05, 0.0, 0.0])), vel=[0.3, 0.0, 0.0], goal_index=2, steps=100)
    base.set_sim_state(s)
    env.tracker.leg, env.tracker.arc = 2, 0.0
    sim = make_sim()
    sim.reset(torch.tensor([0]))
    sim.from_env_state(0, s, 2, 0.0)
    a = np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float32)
    obs, r, term, trunc, info = env.step(a)
    _, _, sr, st, str_, si = sim.step(t1(a))
    assert info["is_success"] and bool(si["success"][0])
    assert term and bool(st[0]) and not trunc and not bool(str_[0])
    sim_obs = si["terminal_obs"][0].numpy()
    assert torch.equal(si["terminal_policy_obs"], si["terminal_obs"])
    assert np.array_equal(obs, base._observation())  # the wrapper passes the raw obs through on success
    # rev 3: restored state, judged against the T6 drift bound
    assert np.abs(obs[32:35] - sim_obs[32:35]).max() < 7.4e-2
    assert np.abs(obs[41:44] - sim_obs[41:44]).max() < 4.9e-3
    assert abs(r - float(sr[0])) < 5 * 4.9e-3 + 0.1 * E3_TIER2
    env.close()


def test_sim_autoreset_row():
    env, _, _ = make_env()
    W = float(env.room[1])
    s = synthetic(env, pos=[1.0, W - 0.06 - 0.06 - 0.001, 1.5], quat=yaw_quat(math.pi / 2), vel=[0.0, 0.5, 0.0],
                  last_rpy=[0.0, 0.0, math.pi / 2], yaw_target=math.pi / 2, steps=37)
    env.close()
    sim = GpuSim(build_pool(range(*FIXTURE_SPAN), workers=2), 1, "cpu", seed=4)
    sim.reset()
    sim.from_env_state(0, s, 0, 1.5)  # mid-leg arc, so a missing tracker reset is visible
    obs, pobs, _r, term, _trunc, info = sim.step(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert bool(term[0]) and bool(info["collision"][0])
    assert torch.equal(info["terminal_obs"], info["model_next_obs"])  # no goal switch on a collision
    goal0 = sim.pool.goals[int((sim.pool.ids == LAYOUT).nonzero()[0, 0]), 0]
    assert torch.allclose(info["terminal_obs"][0, 41:44].double(), goal0 - info["position"][0], atol=1e-6)
    fresh = GpuSim(sim.pool, 1, "cpu")
    want_obs, want_pobs = fresh.reset(sim.layout_index.clone())
    assert torch.equal(obs, want_obs) and torch.equal(pobs, want_pobs)
    for x in (sim.pid.last_rpy, sim.pid.integral_rpy_e, sim.pid.integral_pos_e, sim.yaw_target):
        assert not x.any()
    assert int(sim.goal_index[0]) == 0 and int(sim.steps[0]) == 0 and not sim.previous_action.any()
    assert int(sim.tracker_leg[0]) == 0 and torch.equal(sim.tracker_arc, fresh.tracker_arc)
    assert float(sim.tracker_arc[0]) < 0.1


def test_sim_collision_blocks_reached():
    pool = build_pool([LAYOUT], workers=1)
    goal = pool.goals[0, 0]
    k = int(pool.box_mask[0].sum())
    pool.box_c[0, k] = goal + torch.tensor([0.07 + 0.03, 0.0, 0.0], dtype=F64)  # face 7 cm ahead of the goal
    pool.box_h[0, k] = torch.tensor([0.03, 0.3, 0.3], dtype=F64)
    pool.box_mask[0, k] = True
    sim = GpuSim(pool, 1, "cpu")
    sim.reset(torch.tensor([0]))
    env, _, _ = make_env()
    s = synthetic(env, pos=goal.tolist(), vel=[0.5, 0.0, 0.0])
    env.close()
    sim.from_env_state(0, s, None, 0.0)
    _, _, r, term, _, info = sim.step(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert bool(info["collision"][0]) and bool(term[0])
    assert float((info["position"][0] - goal).norm()) < 0.3
    assert not bool(info["reached"][0]) and int(info["goal_index"][0]) == 0
    assert float(r[0]) < -15.0  # collision weight, no goal bonus


def test_sim_action_cast_and_clip_before_use():
    a64 = torch.tensor([[1.5, -2.0, 0.1, 0.3]], dtype=F64)
    a32 = a64.to(torch.float32).clamp(-1, 1)
    out = []
    for a in (a64, a32):
        sim = make_sim()
        sim.reset(torch.tensor([0]))
        sim.previous_action = torch.tensor([[0.2, 0.7, -0.3, 0.123456789]], dtype=torch.float32)
        obs, _, r, _, _, _ = sim.step(a)
        assert sim.previous_action.dtype == torch.float32 and torch.equal(sim.previous_action, a32)
        out.append((obs, r))
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])


def test_sim_state_dict_resumes_identically():
    pool = build_pool(range(*FIXTURE_SPAN), workers=2)
    cfg = EnvConfig(scenario="challenge", max_steps=12)
    sim = GpuSim(pool, 8, "cpu", seed=7, config=cfg)
    sim.reset()
    actions = torch.rand(20, 8, 4, generator=torch.Generator().manual_seed(2)) * 0.6 - 0.3
    for a in actions[:10]:
        sim.step(a)
    saved = sim.get_state()
    A = [sim.step(a) for a in actions[10:]]
    other = GpuSim(pool, 8, "cpu", seed=99, config=cfg)
    other.reset()
    other.set_state(saved)
    B = [other.step(a) for a in actions[10:]]
    assert any(bool(x[4].any()) for x in A)  # truncation at 12 forces autoreset draws inside the window
    for x, y in zip(A, B):
        for u, v in zip(x[:5], y[:5]):
            assert torch.equal(u, v)
        for key in x[5]:
            assert torch.equal(x[5][key], y[5][key]), key
    assert torch.equal(sim.layout_index, other.layout_index)


def test_sim_policy_obs_matches_subgoal_wrapper():
    env, obs, _info = make_env(subgoal=True)
    base = env.unwrapped
    sim = make_sim()
    _, pobs = sim.reset(torch.tensor([0]))
    assert np.abs(obs[32:44] - pobs[0].numpy()[32:44]).max() < 1e-5
    actions = np.random.default_rng(7).uniform(-1, 1, (40, 4)).astype(np.float32) * np.float32(0.6)
    actions[:, 0] = np.abs(actions[:, 0])
    for a in actions:
        sim.from_env_state(0, env_state(base), env.tracker.leg, env.tracker.arc)
        obs, _r, term, trunc, _info = env.step(a)
        _, _sp, _sr, _st, _, si = sim.step(t1(a))
        got = si["terminal_policy_obs"][0].numpy()
        assert np.abs(obs[32:44] - got[32:44]).max() < 1e-5
        assert np.abs(obs[0:32] - got[0:32]).max() < E3_TIER2
        assert int(sim.tracker_leg[0]) == (env.tracker.leg if not (term or trunc) else 0)
        if term or trunc:
            break
        assert abs(float(sim.tracker_arc[0]) - env.tracker.arc) < 1e-9
    env.close()


def test_sim_float32_runs():
    sim = GpuSim(build_pool(range(*FIXTURE_SPAN), workers=2), 64, "cpu", dtype=torch.float32, seed=1)
    obs, pobs = sim.reset()
    actions = torch.rand(20, 64, 4, generator=torch.Generator().manual_seed(3)) * 2 - 1
    for a in actions:
        obs, pobs, r, _term, _trunc, _info = sim.step(a)
        assert obs.dtype == torch.float32 and torch.isfinite(obs).all() and torch.isfinite(pobs).all()
        assert torch.isfinite(r).all()
    assert sim.rigid.pos.dtype == torch.float32


def test_step_reports_per_iteration_contact_clearance():
    # E5 amendment (2026-12-04): info["contact_clearance"][i, k] is the clearance contact() judged at iteration k,
    # so a contact (not out-of-bounds) collision happens at the first k with clearance < DELTA
    from dreamnav.gpusim.strata import strata_states

    pool = build_pool([0, 1, 2])
    cs = strata_states("collision_steps", 24, 7, pool)
    from dreamnav.gpusim.gate import strata_env_state

    sim = GpuSim(build_pool(sorted({int(x) for x in cs["layout_id"]})), n_envs=24, device="cpu",
                 dtype=torch.float64, config=EnvConfig(scenario="challenge"))
    for i in range(24):
        sim.from_env_state(i, strata_env_state(cs, i), None, 0.0)
    *_, info = sim.step(torch.as_tensor(cs["action"], dtype=torch.float32))
    cl = info["contact_clearance"].numpy()
    cfg = EnvConfig(scenario="challenge")
    assert cl.shape == (24, cfg.control_hz // cfg.navigation_hz)
    it = info["collision_iter"].numpy()
    below = cl < geometry.DELTA
    first = np.where(below.any(1), below.argmax(1), -1)
    contact_rows = first >= 0
    assert contact_rows.sum() >= 5
    # out-of-bounds can only make a collision earlier, never later
    assert ((it[contact_rows] <= first[contact_rows]) & (it[contact_rows] >= 0)).all()
    assert (np.isfinite(cl[np.arange(24), np.maximum(it, 0)])).all()
