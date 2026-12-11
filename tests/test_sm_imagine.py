import math

import torch
from sm_fixtures import row_from_sim, tiny_pool

from dreamnav.config import EnvConfig
from dreamnav.gpusim.constants import CYL_RADIUS
from dreamnav.gpusim.sim import GpuSim
from dreamnav.gpusim.subgoal import batched_subgoal
from dreamnav.supermimic import imagine
from dreamnav.supermimic.imagine import ImaginedEnv
from dreamnav.supermimic.nets import Dynamics, GruDynamics

BOX_FACE_Y = 1.3   # tiny_pool box: centre y 1.5, half 0.2


class ZeroDyn(Dynamics):
    """Dynamics(hidden=(8,)) whose last Linear is zero (prediction 0), frozen; records the action it was given."""

    def __init__(self):
        super().__init__(hidden=(8,))
        torch.nn.init.zeros_(self.mlp[-1].weight)
        torch.nn.init.zeros_(self.mlp[-1].bias)
        self.requires_grad_(False)
        self.seen = None

    def forward(self, rep, action, aux, hidden=None):
        self.seen = action
        return super().forward(rep, action, aux, hidden)


class SlideDyn(torch.nn.Module):
    """Moves the position by 0.01 * action[:, :3] and keeps the attitude exactly (a level start stays level)."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, rep, action, aux, hidden=None):
        return torch.cat([aux[:, 0:3] + 0.01 * action[:, 0:3], aux[:, 3:]], dim=-1), rep, None


def live_dyn(seed=0):
    torch.manual_seed(seed)
    return Dynamics(hidden=(8,))


def make_env(dyn=None, **kw):
    return ImaginedEnv(ZeroDyn() if dyn is None else dyn, tiny_pool(), EnvConfig(scenario="challenge"), **kw)


def make_row(pos, yaw=0.0, v_b=(0.0, 0.0, 0.0), goal_index=0, tracker_leg=-1, tracker_arc=0.0):
    """A replay batch (one row per position) at rest in attitude: yaw only, yaw_target = yaw, last_rpy = rpy."""
    pos = torch.tensor(pos, dtype=torch.float32).reshape(-1, 3)
    n = pos.shape[0]
    c, s = math.cos(yaw), math.sin(yaw)
    full = torch.zeros(n, 20)
    full[:, 0:3] = pos
    full[:, 3:7] = torch.tensor([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)])
    full[:, 7:10] = torch.tensor([c * v_b[0] - s * v_b[1], s * v_b[0] + c * v_b[1], v_b[2]])
    full[:, 15] = yaw
    full[:, 19] = yaw

    def ints(v):
        return torch.as_tensor(v, dtype=torch.int64).expand(n).clone()

    return {
        "full": full,
        "action": torch.zeros(n, 4),
        "prev_action": torch.zeros(n, 4),
        "layout_index": ints(0),
        "goal_index": ints(goal_index),
        "tracker_leg": ints(tracker_leg),
        "tracker_arc": torch.full((n,), float(tracker_arc), dtype=torch.float64),
        "terminated": torch.zeros(n, dtype=torch.bool),
        "truncated": torch.zeros(n, dtype=torch.bool),
    }


def test_imagined_obs_equals_sim_obs_on_replay_rows():
    sim = GpuSim(tiny_pool(), n_envs=4, device="cpu", subgoal=True)
    env = make_env()
    actions = torch.tensor([[0.8, 0.1, 0.0, 0.2], [0.5, -0.3, 0.2, -0.4], [1.0, 0.0, -0.1, 0.0],
                            [0.2, 0.4, 0.1, 0.6]])
    _, policy_obs = sim.reset()
    checked = 0
    for step in range(6):
        if step in (0, 1, 5):
            got = env.reset(row_from_sim(sim))
            assert got["policy"].shape == (4, 44) and got["policy"].dtype == torch.float32
            assert torch.allclose(got["policy"], policy_obs, atol=2e-5)
            assert torch.equal(got["goal"], got["policy"][:, 41:44])
            checked += 1
        if step < 5:
            _, policy_obs, _, terminated, truncated, _ = sim.step(actions)
            assert not bool((terminated | truncated).any())
    assert checked == 3


def test_imagine_step_constant_velocity():
    env = make_env()
    obs0 = env.reset(make_row([[-1.7, 0.0, 1.0]], v_b=(0.5, 0.0, 0.0)))
    assert abs(float(obs0["goal"][0, 0]) - 0.7) < 1e-6
    obs, reward, _ = env.step(torch.zeros(1, 4))
    assert abs(float(env.aux[0, 0]) + 1.65) < 1e-6
    assert abs(float(obs["goal"][0, 0] - obs0["goal"][0, 0]) + 0.05) < 1e-6
    assert torch.equal(obs["policy"][:, 41:44], obs["goal"])
    assert abs(float(reward[0]) - (5 * 0.05 - 0.01)) < 1e-5


def test_imagine_reward_literal():
    dyn = ZeroDyn()
    env = make_env(dyn)
    env.reset(make_row([[-2.0, 0.0, 1.0]]))
    action = torch.tensor([[3.0, 0.0, 0.0, 0.0]])
    _, reward, _ = env.step(action)
    assert reward.shape == (1,)
    assert abs(float(reward[0]) - (-0.03 * 1.0 - 0.01)) < 1e-5
    assert float(env.last_terms["p_coll"][0]) < 1e-6
    assert torch.equal(dyn.seen, action)   # the dynamics get the RAW action


def test_imagine_reward_uses_clipped_action():
    env = make_env()
    env.reset(make_row([[-2.0, 0.0, 1.0]]))
    action = torch.tensor([[3.0, 0.0, 0.0, 0.0]])
    env.step(action)
    _, reward, _ = env.step(action)
    assert abs(float(reward[0]) + 0.01) < 1e-5


def test_term_prob_bounds():
    env = make_env()
    env.reset(make_row([[-2.0, 0.0, 0.08]]))
    obs, reward, term = env.step(torch.zeros(1, 4))
    t = env.last_terms
    assert abs(float(t["p_bounds"][0]) - 0.5) < 1e-4
    assert float(term[0]) > 0.5
    assert float(t["p_coll"][0]) > 0.5
    clear = torch.clamp(0.3 - obs["policy"][:, :32].amin(-1), min=0.0)
    assert torch.allclose(reward, -20.0 * t["p_coll"] - 0.1 * clear - 0.01, atol=1e-5)
    env.reset(make_row([[0.0, 0.0, 0.5]]))
    _, _, term = env.step(torch.zeros(1, 4))
    assert term.shape == (1,) and float(term[0]) < 1e-6


def test_term_prob_contact_monotone():
    env = make_env()
    env.reset(make_row([[0.0, BOX_FACE_Y - CYL_RADIUS - gap, 1.0] for gap in (0.10, 0.03, 0.005)]))
    env.step(torch.zeros(3, 4))
    p = env.last_terms["p_contact"]
    assert float(p[0]) < float(p[1]) < float(p[2])
    assert float(p[2]) > 0.4


def test_p_succ_literal():
    env = make_env()
    env.reset(make_row([[2.7, 0.0, 1.0]], goal_index=2))
    env.step(torch.zeros(1, 4))
    assert abs(float(env.last_terms["p_succ"][0]) - 0.5) < 1e-4
    env.reset(make_row([[2.7, 0.0, 1.0]], goal_index=0))
    env.step(torch.zeros(1, 4))
    assert float(env.last_terms["p_succ"][0]) == 0.0


def test_term_prob_combination():
    env = make_env()
    rows = [[-2.0, 0.0, 0.085], [0.0, BOX_FACE_Y - CYL_RADIUS - 0.005, 1.0], [2.75, 0.0, 1.0]]
    env.reset(make_row(rows, goal_index=[0, 0, 2]))
    _, _, term = env.step(torch.zeros(3, 4))
    t = env.last_terms
    assert float(t["p_bounds"][0]) > 0.05 and float(t["p_contact"][1]) > 0.05 and float(t["p_succ"][2]) > 0.05
    expected = 1 - (1 - t["p_bounds"]) * (1 - t["p_contact"]) * (1 - t["p_succ"])
    assert torch.allclose(term, expected, atol=1e-6)
    assert torch.allclose(t["p_coll"], 1 - (1 - t["p_bounds"]) * (1 - t["p_contact"]), atol=1e-6)


def test_critic_obs_subgoal_is_body_frame():
    env = make_env()
    obs = env.reset(make_row([[3.0, -1.0, 1.0]], yaw=math.pi / 2, goal_index=3))   # goals[2] is 1 m ahead, world +y
    assert obs["critic"].shape == (1, 53) and obs["critic"].dtype == torch.float32
    assert obs["goal"].shape == (1, 3)
    assert torch.allclose(obs["policy"][:, 41:44], torch.tensor([[0.0, 1.0, 0.0]]), atol=1e-5)
    assert torch.allclose(obs["critic"][:, 15:18], torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-5)
    assert torch.equal(obs["critic"][:, 0:15], env.rep)
    assert torch.equal(obs["critic"][:, 18:50], obs["policy"][:, 0:32])


def test_critic_obs_goal_index_onehot():
    env = make_env()
    obs = env.reset(make_row([[-2.0, 0.0, 1.0]] * 4, goal_index=[0, 1, 2, 3]))
    expected = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    assert torch.equal(obs["critic"][:, 50:53], expected)
    assert obs["policy"].shape == (4, 44)
    obs = env.reset(make_row([[-1.25, 0.0, 1.0]]))
    assert torch.equal(obs["critic"][:, 50:53], torch.tensor([[1.0, 0.0, 0.0]]))
    obs, _, _ = env.step(torch.zeros(1, 4))
    assert torch.equal(obs["critic"][:, 50:53], torch.tensor([[0.0, 1.0, 0.0]]))


def test_imagine_goal_advance():
    env = make_env()
    start = [[-1.25, 0.0, 1.0]]
    env.reset(make_row(start, tracker_leg=0, tracker_arc=1.75))
    assert int(env.tracker_leg[0]) == 0 and abs(float(env.tracker_arc[0]) - 1.75) < 1e-6
    obs, reward, _ = env.step(torch.zeros(1, 4))
    assert int(env.goal_index[0]) == 1
    assert bool(env.last_terms["reached"][0])
    assert abs(float(reward[0]) - (5.0 - 0.01)) < 1e-5
    pool = tiny_pool()
    position = torch.tensor(start, dtype=torch.float64)
    point, arc = batched_subgoal(pool.paths[0, 1][None], pool.goals[0, 1][None], position,
                                 torch.zeros(1, dtype=torch.float64))
    assert int(env.tracker_leg[0]) == 1
    assert torch.allclose(env.tracker_arc, arc, atol=1e-9)
    assert torch.allclose(obs["goal"], (point - position).float(), atol=1e-6)
    assert float(obs["goal"][0, 0]) > 1.0 and float(obs["goal"][0, 1:].abs().max()) < 1e-6
    env.reset(make_row([[2.9, 0.0, 1.0]], goal_index=3))
    _, reward, _ = env.step(torch.zeros(1, 4))
    assert int(env.goal_index[0]) == 3
    assert not bool(env.last_terms["reached"][0])
    assert abs(float(reward[0]) + 0.01) < 1e-5


def test_reached_bonus_has_no_grad():
    def run(bonus):
        env = ImaginedEnv(live_dyn(), tiny_pool(), EnvConfig(scenario="challenge", goal_bonus=bonus))
        env.reset(make_row([[-1.25, 0.0, 1.0]], yaw=0.3))
        action = torch.tensor([[0.3, -0.2, 0.1, 0.4]], requires_grad=True)
        _, reward, _ = env.step(action)
        (grad,) = torch.autograd.grad(reward.sum(), action)
        return reward.detach(), grad, env.last_terms["reached"]

    r5, g5, hit = run(5.0)
    r0, g0, _ = run(0.0)
    assert bool(hit.all())
    assert abs(float(r5[0] - r0[0]) - 5.0) < 1e-5
    assert float(g5.abs().sum()) > 0
    assert torch.equal(g5, g0)


def test_subgoal_grad_is_minus_identity(monkeypatch):
    seen = []
    real = imagine.batched_subgoal

    def spy(paths, waypoint, position, start_arc, **kw):
        seen.append(position.requires_grad)
        return real(paths, waypoint, position, start_arc, **kw)

    monkeypatch.setattr(imagine, "batched_subgoal", spy)
    env = make_env(live_dyn())
    env.reset(make_row([[-2.0, 0.0, 1.0], [0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [2.0, 0.0, 1.0]], yaw=0.3,
                       goal_index=[0, 1, 2, 3]))
    action = torch.full((4, 4), 0.2, requires_grad=True)
    obs, _, _ = env.step(action)
    assert env.aux.requires_grad
    assert not bool(env.last_terms["reached"].any())
    (grad,) = torch.autograd.grad(obs["goal"].sum(), env.aux)
    assert torch.allclose(grad[:, 0:3], -torch.ones(4, 3), atol=1e-6)
    assert float(grad[:, 3:].abs().max()) == 0.0
    assert seen == [False, False]


def test_last_action_not_detached():
    env = make_env()
    env.reset(make_row([[-2.0, 0.0, 1.0]]))
    a1 = torch.tensor([[0.5, -0.2, 0.1, 0.3]], requires_grad=True)
    a2 = torch.tensor([[0.1, 0.4, -0.3, 0.0]])
    env.step(a1)
    _, reward2, _ = env.step(a2)
    (grad,) = torch.autograd.grad(reward2.sum(), a1)
    assert float(grad.abs().sum()) > 0
    assert torch.allclose(grad, 0.06 * (a2 - a1.detach()), atol=1e-6)


def test_reset_detaches():
    env = make_env()
    row = make_row([[-2.0, 0.0, 1.0]], yaw=0.3)
    row["full"].requires_grad_(True)
    row["prev_action"].requires_grad_(True)
    obs = env.reset(row)
    assert not env.aux.requires_grad
    assert not env.rep.requires_grad
    assert not env.last_action.requires_grad
    assert not obs["policy"].requires_grad and not obs["critic"].requires_grad
    assert env.hidden is None


def test_gru_burn_in_changes_hidden_not_state():
    torch.manual_seed(0)
    env = make_env(GruDynamics())
    row = make_row([[-2.0, 0.0, 1.0], [0.0, 0.0, 1.0]], yaw=0.3)
    full = row["full"][:, None].repeat(1, 6, 1)
    full[:, :5, 7:10] += 0.2
    history = {"full": full, "action": torch.randn(2, 6, 4) * 0.5}
    action = torch.tensor([[0.2, 0.1, 0.0, 0.3], [-0.4, 0.2, 0.1, 0.0]])
    none = torch.zeros(2, 6, dtype=torch.bool)

    def first_step(hist, pad):
        env.reset(row, hist, pad)
        assert (env.hidden is None) == (hist is None)
        assert hist is None or not env.hidden.requires_grad
        aux, rep = env.aux.clone(), env.rep.clone()
        return aux, rep, env.step(action)[0]["policy"].detach()

    aux0, rep0, out0 = first_step(None, None)
    aux1, rep1, out1 = first_step(history, none)
    assert torch.equal(aux1, aux0) and torch.equal(rep1, rep0)
    assert float((out1 - out0).abs().max()) > 1e-5

    padded = torch.ones(2, 6, dtype=torch.bool)
    padded[:, -1] = False
    assert torch.equal(first_step(history, padded)[2], out0)

    # padded slots leave the hidden state alone: frames 0..2 padded, their content must not matter
    partial = none.clone()
    partial[:, :3] = True
    other = {"full": full.clone(), "action": history["action"].clone()}
    other["full"][:, :3, 7:10] -= 0.5
    other["action"][:, :3] = 1.0
    out_a = first_step(history, partial)[2]
    out_b = first_step(other, partial)[2]
    assert torch.equal(out_a, out_b)
    assert float((out_a - out1).abs().max()) > 1e-6
    assert float((out_a - out0).abs().max()) > 1e-6


def test_step_grad_reaches_action():
    start = make_row([[0.0, BOX_FACE_Y - CYL_RADIUS - 0.03, 1.0]], yaw=0.3)
    env = make_env(live_dyn())
    env.reset(start)
    action = torch.tensor([[0.2, 0.3, -0.1, 0.1]], requires_grad=True)
    obs, reward, term = env.step(action)
    (g_lidar,) = torch.autograd.grad(obs["policy"][:, 0:32].sum(), action, retain_graph=True)
    assert float(g_lidar.abs().sum()) > 0
    (g_term,) = torch.autograd.grad(term.sum(), action, retain_graph=True)
    (g_reward,) = torch.autograd.grad(reward.sum(), action, retain_graph=True)
    (g_obs,) = torch.autograd.grad(obs["policy"].sum(), action)
    for g in (g_term, g_reward, g_obs):
        assert bool(torch.isfinite(g).all())
    assert float(g_term.abs().sum()) > 0
    assert float(g_reward.abs().sum()) > 0

    frozen = make_env(live_dyn(), lidar_grad=False)
    frozen.reset(start)
    obs2, reward2, _ = frozen.step(action)
    assert torch.equal(obs2["policy"].detach(), obs["policy"].detach())
    assert torch.equal(reward2.detach(), reward.detach())
    (g_lidar,) = torch.autograd.grad(obs2["policy"][:, 0:32].sum(), action)
    assert float(g_lidar.abs().sum()) == 0.0

    # exactly level attitude: every gradient stays finite (T6: lidar_ranges gives NaN there, lidar_ranges_grad does not)
    level = make_env(SlideDyn())
    level.reset(make_row([[0.0, BOX_FACE_Y - CYL_RADIUS - 0.03, 1.0]]))
    obs3, reward3, term3 = level.step(action)
    (g_level,) = torch.autograd.grad(obs3["policy"].sum() + obs3["critic"].sum() + reward3.sum() + term3.sum(), action)
    assert bool(torch.isfinite(g_level).all())
    assert float(g_level[0, 0:3].abs().min()) > 0


def test_no_success_term_drops_p_succ_from_term_prob():
    # spec section 12 variant N: term_prob = p_coll; p_succ is still computed; the reward does not change.
    rows = [[-2.0, 0.0, 0.085], [0.0, BOX_FACE_Y - CYL_RADIUS - 0.005, 1.0], [2.75, 0.0, 1.0]]
    on, off = make_env(no_success_term=True), make_env()
    assert on.no_success_term is True and off.no_success_term is False
    on.reset(make_row(rows, goal_index=[0, 0, 2]))
    off.reset(make_row(rows, goal_index=[0, 0, 2]))
    _, r_on, term_on = on.step(torch.zeros(3, 4))
    _, r_off, term_off = off.step(torch.zeros(3, 4))
    t = on.last_terms
    assert float(t["p_succ"][2]) > 0.05
    assert torch.equal(term_on, t["p_coll"])
    assert float(term_off[2]) > float(term_on[2]) + 0.05
    assert torch.equal(term_on[:2], term_off[:2])
    assert torch.equal(r_on, r_off)
    assert torch.equal(on.goal_index, off.goal_index)


def test_final_goal_stats():
    # spec section 12 addition 4: share of rollouts past goal 3 and their mean distance to goal 3.
    env = make_env(no_success_term=True)
    env.reset(make_row([[2.9, 0.0, 1.0], [0.0, 0.0, 1.0]], goal_index=[2, 0]))
    env.step(torch.zeros(2, 4))
    assert env.goal_index.tolist() == [3, 0]
    stats = env.final_goal_stats()
    assert set(stats) == {"Imag/final_reached", "Imag/final_dist_after"}
    assert all(type(v) is float for v in stats.values())
    expected = float((env.goals[0, 2] - env.aux[0, 0:3]).norm())
    assert 0.0 < expected < 0.3
    assert stats["Imag/final_reached"] == 0.5
    assert abs(stats["Imag/final_dist_after"] - expected) < 1e-6
    env.reset(make_row([[2.0, 0.0, 1.0], [0.0, 0.0, 1.0]], goal_index=[2, 0]))
    env.step(torch.zeros(2, 4))
    assert env.final_goal_stats() == {"Imag/final_reached": 0.0, "Imag/final_dist_after": 0.0}
