"""Phase 12r T13: gate harness and throughput probe (tests written by Claude; plan-part1.md T13, spec §P1.3).

Synthetic inputs and one short random-policy reference flight (no checkpoints, CPU). The E3 tests plant gross rays
on a hand-built box so that the tangency rule (plan "Frozen E3 thresholds") decides pass/fail by itself.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dreamnav.config import EnvConfig
from dreamnav.gpusim import constants as C
from dreamnav.gpusim import gate
from dreamnav.gpusim.dynamics import Conventions
from dreamnav.gpusim.geometry import DELTA, lidar_ranges
from dreamnav.gpusim.layout_pool import _one, build_pool
from dreamnav.gpusim.reference import fly_and_log, save_log
from dreamnav.gpusim.strata import PID_KINDS, strata_states

CFG = EnvConfig(scenario="challenge")
LAYOUT = 700510
POLICY_SEED = 1  # random policy: 87 steps on LAYOUT, ends in a collision (tests/test_gpusim_reference.py)
RAY = 8  # LIDAR_DIRECTIONS[8] = (0.9659, 0.0, -0.2588): y component exactly 0 at the identity quaternion
ROWS = 100  # 3200 rays: one gross ray is 3.125e-4 <= 5e-4, two are 6.25e-4 > 5e-4
REPO = Path(__file__).resolve().parents[1]


def random_policy(seed):
    rng = np.random.default_rng(seed)
    return lambda obs: rng.uniform(-1, 1, 4)


@pytest.fixture(scope="module")
def flight():
    return fly_and_log(random_policy(POLICY_SEED), [LAYOUT], CFG)


@pytest.fixture(scope="module")
def pool():
    return build_pool([LAYOUT], workers=1)


@pytest.fixture(scope="module")
def pid_strata20():
    return {k: strata_states(k, 20, 3 + i, None) for i, k in enumerate(PID_KINDS)}


# ------------------------------------------------------------------ thresholds
def test_thresholds_are_the_frozen_values():
    T = gate.THRESHOLDS
    assert T["E1"] == {"rpm_abs": 1e-6 * C.MAX_RPM}
    assert T["E2"] == {"strict": {"pos": 1e-9, "vel": 1e-8, "ang_vel": 1e-7, "quat_angle": 1e-8},
                       "fallback": {"pos": 1e-7, "vel": 1e-6, "ang_vel": 1e-5, "quat_angle": 1e-7}}
    assert T["E3"] == {"tier1": (1e-4, 0.99), "tier2": (0.05, 0.999), "gross": (0.1, 5e-4), "tangent_miss": 1.0e-3,
                       "tangent_graze": 2.0e-4}
    assert T["E4"] == {"agree": 0.99, "band": 5e-4}
    assert T["E4"]["agree"] == 0.99
    assert T["E5"] == {"pos": 1e-6, "obs_state": 1e-5, "lidar": T["E3"], "reward_residual": 1e-5, "n_free": 1000,
                       "n_coll": 100}  # spec rev 5
    assert T["E5"]["lidar"] is T["E3"]
    assert set(T["E5H"]) == {"pos", "vel", "ang_vel", "rpy"}  # T15: filled from the restore-drift curve
    assert all(len(v) == 9 and v[0] == 0.0 and min(v[1:]) > 0 for v in T["E5H"].values())
    assert T["E6"] == {"outcome_agree": 48, "gp": 0.02, "pos10": 0.01, "frac10": 0.95}


# ------------------------------------------------------------------ E1, E2
def test_e1_e2_pass_on_tiny_inputs(flight, pid_strata20):
    r1 = gate.e1(flight, pid_strata20)
    assert r1["pass"] is True
    assert r1["metrics"]["n"] == int(np.isfinite(flight["ctrl_rpm"][..., 0]).sum()) + 80
    r2 = gate.e2(flight, pid_strata20)
    assert r2["pass"] is True
    assert r2["metrics"]["n"] == len(flight["pos"]) + 80
    assert all(r2["checks"][f"strict.{ch}"] for ch in gate.E2_CHANNELS)


def test_e1_flags_a_wrong_rpm(flight):
    bad = dict(flight)
    bad["ctrl_rpm"] = flight["ctrl_rpm"].copy()
    bad["ctrl_rpm"][3, 2, 1] += 0.05  # 0.05 rpm > 1e-6 * MAX_RPM = 0.0217
    r = gate.e1(bad, {})
    assert r["pass"] is False
    assert 0.05 - 1e-3 < r["metrics"]["rpm_abs"] < 0.05 + 1e-3


def test_e2_flags_a_planted_defect(pid_strata20):
    r = gate.e2(None, pid_strata20, conv=Conventions(gyro=False))
    assert r["pass"] is False
    assert r["checks"]["fallback.ang_vel"] is False


def test_e2_passes_only_on_the_strict_bound(pid_strata20, monkeypatch):
    # T4 reached the strict bound (part1-results §E2-fit), so E2 must pass on strict, not on the fallback
    strict = dict(gate.THRESHOLDS["E2"]["strict"], vel=1e-30)
    monkeypatch.setitem(gate.THRESHOLDS["E2"], "strict", strict)
    r = gate.e2(None, pid_strata20)
    assert r["checks"]["fallback.vel"] is True
    assert r["checks"]["strict.vel"] is False
    assert r["pass"] is False


# ------------------------------------------------------------------ E3
def e3_case(box_y, bullet_ray, rows=ROWS, planted=(0,)):
    """ROWS identical level poses at (0, 0, 1.5); one box x in [1, 3], z in [0, 2], whose -y face is at y = box_y.
    Bullet's range of ray RAY in the planted rows is bullet_ray; every other ray equals the replica exactly."""
    bc = np.array([[2.0, box_y + 0.1, 1.0]])
    bh = np.array([[1.0, 0.1, 1.0]])
    pos = np.tile([0.0, 0.0, 1.5], (rows, 1))
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (rows, 1))
    n = rows
    rep = lidar_ranges(torch.tensor(pos), torch.tensor(quat), torch.tensor(bc)[None].expand(n, -1, -1),
                       torch.tensor(bh)[None].expand(n, -1, -1), torch.ones(n, 1, dtype=torch.bool)).numpy()
    obs = np.zeros((rows, 44), dtype=np.float32)
    obs[:, :32] = rep
    for i in planted:
        obs[i, RAY] = bullet_ray
    log = {"layout_id": np.full(rows, 7), "next_pos": pos, "next_quat": quat, "next_obs": obs}
    return log, {7: (bc, bh)}, rep


@pytest.mark.parametrize("box_y, tangent", [(0.0005, True), (0.005, False)])
def test_e3_tangency_check(box_y, tangent):
    """Bullet shorter: Bullet reports 2.09 m on a box the exact ray misses; the replica sees 5.0 m (no hit).
    A 0.5 mm miss is inside tangent_miss (1.0 mm) and passes; a 5 mm miss is the same gross ray but not tangent."""
    log, boxes, rep = e3_case(box_y, 2.09)
    assert rep[0, RAY] == C.LIDAR_RANGE
    r = gate.e3(log, boxes)
    assert r["metrics"]["gross"] == 1 / (ROWS * 32)
    assert r["metrics"]["tier1"] == (ROWS * 32 - 1) / (ROWS * 32)
    assert r["checks"]["gross"] is True
    assert r["metrics"]["nontangent"] == (0 if tangent else 1)
    assert r["checks"]["nontangent"] is tangent
    assert r["pass"] is tangent


@pytest.mark.parametrize("box_y, tangent", [(-0.0001, True), (-0.0005, False), (-0.05, False)])
def test_e3_tangency_check_bullet_longer(box_y, tangent):
    """Bullet longer: the replica hits the box face at x = 1 (1.035 m), Bullet reports no hit (5.0 m). A 0.1 mm
    graze is inside tangent_graze (0.2 mm) and passes; 0.5 mm (inside tangent_miss, outside tangent_graze) and a
    50 mm deep pass through the box are not tangent."""
    log, boxes, rep = e3_case(box_y, C.LIDAR_RANGE)
    assert abs(rep[0, RAY] - (C.LIDAR_START + (1.0 - 0.09 * 0.9659258262890683) / 0.9659258262890683)) < 1e-12
    r = gate.e3(log, boxes)
    assert r["metrics"]["gross"] == 1 / (ROWS * 32)
    assert r["metrics"]["nontangent"] == (0 if tangent else 1)
    assert r["pass"] is tangent


def test_tangency_values():
    log, boxes, _ = e3_case(0.0005, 2.09)
    o, d = gate.rays(log["next_pos"][:1], log["next_quat"][:1], [RAY])
    bc = np.vstack([boxes[7][0], gate.PLANE_CENTER])
    bh = np.vstack([boxes[7][1], gate.PLANE_HALF])
    kind, value = gate.tangency(o[0], d[0], 2.09, 5.0, bc, bh)
    assert kind == "short"
    assert abs(value - 0.0005) < 1e-12
    kind, value = gate.tangency(o[0], d[0], 5.0, 2.09, bc, bh)  # replica "hit" at 2.09 m on the same box
    assert kind == "long"
    assert abs(value - (-0.0005)) < 1e-12  # the ray never enters: negative depth


def test_e3_gross_rate_bound():
    log, boxes, _ = e3_case(0.0005, 2.09, planted=(0, 1))  # two tangent gross rays: 6.25e-4 > 5e-4
    r = gate.e3(log, boxes)
    assert r["metrics"]["gross"] == 2 / (ROWS * 32)
    assert r["metrics"]["nontangent"] == 0
    assert r["checks"]["gross"] is False
    assert r["pass"] is False


def test_e3_tier2_bound():
    log, boxes, rep = e3_case(0.0005, 0.0, planted=())
    log["next_obs"][:4, RAY] = rep[:4, RAY] - 0.06  # 4 rays off by 6 cm (not gross): tier2 0.99875 < 0.999
    r = gate.e3(log, boxes)
    assert r["metrics"]["tier2"] == (ROWS * 32 - 4) / (ROWS * 32)
    assert r["checks"]["tier1"] is True
    assert r["checks"]["tier2"] is False
    assert r["metrics"]["gross"] == 0.0
    assert r["pass"] is False


def test_e3_clean_log_passes():
    log, boxes, _ = e3_case(0.0005, 0.0, planted=())
    r = gate.e3(log, boxes)
    assert r["metrics"] == {"tier1": 1.0, "tier2": 1.0, "gross": 0.0, "nontangent": 0, "n_rays": ROWS * 32}
    assert r["pass"] is True


# ------------------------------------------------------------------ E4
def test_e4_agreement_counts_all_samples():
    bullet = np.array([True] * 10 + [False] * 90)
    rep = bullet.copy()
    rep[:2] = False  # two contacts missed by the replica, both at clearance DELTA + 0.3 mm
    clear = np.full(100, 0.02)
    clear[:2] = DELTA + 3e-4
    s = gate.e4_score(rep, bullet, clear)
    assert s["agree"] == 0.98
    assert s["n_disagree"] == 2
    assert abs(s["band"] - 3e-4) < 1e-12
    r = gate.e4_result(s)
    assert r["checks"]["agree"] is False
    assert r["checks"]["band"] is True
    assert r["pass"] is False


def test_e4_band_and_pass():
    bullet = np.array([True] * 10 + [False] * 190)
    rep = bullet.copy()
    rep[0] = False  # 199/200 = 0.995 >= 0.99
    clear = np.full(200, 0.02)
    clear[0] = DELTA + 6e-4  # outside the 0.5 mm band
    r = gate.e4_result(gate.e4_score(rep, bullet, clear))
    assert r["metrics"]["agree"] == 0.995
    assert r["checks"]["agree"] is True
    assert r["checks"]["band"] is False
    clear[0] = DELTA - 4e-4
    r = gate.e4_result(gate.e4_score(rep, bullet, clear))
    assert r["pass"] is True


def test_e4_runs_on_near_surface_strata(pool):
    s = {"near_surface": strata_states("near_surface", 30, 5, pool)}
    r = gate.e4(s)
    assert r["metrics"]["n"] == 30
    assert r["metrics"]["agree"] >= 0.9


# ------------------------------------------------------------------ E5
def test_e5_collision_iter_mapping():
    m = gate.collision_iter_match(np.array([4, 4, 6, 6]), np.array([True, True, False, False]),
                                  np.array([3, 4, -1, 5]))
    assert m.tolist() == [True, False, True, False]


def test_e5_reward_residual_removes_only_the_clearance_term():
    # reward has -0.1*c, so a pure clearance difference shifts r by -0.1*dc and must leave residual 0 (erratum)
    lid_ref = np.full((2, 32), 1.0)
    lid_rep = np.full((2, 32), 1.0)
    lid_ref[:, 0] = [0.20, 0.25]  # c_ref = 0.10, 0.05
    lid_rep[:, 0] = [0.21, 1.00]  # c_rep = 0.09, 0.00
    r_rep = np.array([0.3, -0.1])
    r_ref = r_rep - 0.1 * np.array([0.10 - 0.09, 0.05 - 0.0])
    assert np.abs(gate.reward_residual(r_ref, r_rep, lid_ref, lid_rep)).max() < 1e-12
    r_bad = r_ref + np.array([0.0, 2e-5])  # a dynamics difference survives the clearance removal
    assert abs(gate.reward_residual(r_bad, r_rep, lid_ref, lid_rep)[1] - 2e-5) < 1e-12


def test_e5_on_a_logged_flight(flight):
    assert flight["collision"][-1] and int(flight["collision"].sum()) == 1
    r = gate.e5(flight, None)
    m, c = r["metrics"], r["checks"]
    assert m["free.n"] == len(flight["pos"]) - 1
    assert m["free.pos"] < 1e-6
    assert m["free.obs_state"] < 1e-5
    assert m["free.reward_residual"] <= 1e-5
    assert m["free.done"] == 0
    assert m["coll.n"] == 1
    assert m["coll.flags"] == 0 and m["coll.collision_iter"] == 0
    assert c["coll.unexcused"] is True and c["coll.excused"] is True and m["coll.excused"] == 0
    assert c["free.n"] is False and c["coll.n"] is False and r["pass"] is False
    bad = {k: v.copy() for k, v in flight.items()}
    bad["next_pos"][5] += [1e-3, 0.0, 0.0]
    bad["aviary_steps"][-1] += 1  # the crash row now claims one more aviary.step than the replica's collision_iter
    rb = gate.e5(bad, None)
    assert abs(rb["metrics"]["free.pos"] - 1e-3) < 1e-5
    assert rb["checks"]["free.pos"] is False
    assert rb["metrics"]["coll.collision_iter"] == 1


def test_e5_adds_the_collision_stratum(flight, pool):
    cs = strata_states("collision_steps", 3, 2, pool)
    r = gate.e5(flight, {"collision_steps": cs})
    assert r["metrics"]["coll.n"] == 1 + 3


# ------------------------------------------------------------------ Gate 2
def test_e5h_refuses_without_bound(flight, monkeypatch):
    monkeypatch.setitem(gate.THRESHOLDS, "E5H", None)
    with pytest.raises(ValueError):
        gate.e5h(flight, horizon=8)


def test_e5h_flags_a_planted_drift(flight, monkeypatch):
    bound = {"pos": 1e-3, "vel": 1e-2, "ang_vel": 1e-1, "rpy": 1e-2}
    monkeypatch.setitem(gate.THRESHOLDS, "E5H", {ch: {h: v for h in range(1, 9)} for ch, v in bound.items()})
    good = gate.e5h(flight, horizon=8)
    assert good["metrics"]["n"] == len(flight["pos"]) - 8  # the last row is the crash: every 8-window before it
    assert good["pass"] is True
    bad = {k: v.copy() for k, v in flight.items()}
    k = 20
    bad["next_pos"][k + 1] += [10 * bound["pos"], 0.0, 0.0]  # state k+2 shifted by 10x the h=2 pos bound
    r = gate.e5h(bad, horizon=8)
    assert r["pass"] is False
    assert r["checks"]["pos.h2"] is False
    assert r["metrics"]["pos.h2"] >= 9 * bound["pos"]


def _ends_row_zero(goal_distance=None, truncate=False):
    """GpuSim whose row 0 ends at h3 in the replica only (success at `goal_distance`, or a truncation), with the
    autoreset spawn jump mimicked after info["position"] was taken."""
    class EndsRowZero(gate.GpuSim):
        calls = 0

        def step(self, action):
            obs, pobs, reward, term, trunc, info = super().step(action)
            EndsRowZero.calls += 1
            if EndsRowZero.calls == 3:
                if truncate:
                    trunc[0] = True
                else:
                    term[0] = True
                    info["success"][0] = True
                    info["model_next_obs"][0, 41:44] = torch.as_tensor([goal_distance, 0.0, 0.0])
                self.rigid.pos[0] += 100.0
                self.rigid.vel[0] += 100.0
                self.rigid.ang_vel[0] += 100.0
                self.rigid.quat[0] = torch.as_tensor([0.0, 0.7071067811865476, 0.0, 0.7071067811865476],
                                                     dtype=self.rigid.quat.dtype)
            return obs, pobs, reward, term, trunc, info
    return EndsRowZero


@pytest.fixture
def e5h_bound(monkeypatch):
    bound = {"pos": 1e-3, "vel": 1e-2, "ang_vel": 1e-1, "rpy": 1e-2}
    monkeypatch.setitem(gate.THRESHOLDS, "E5H", {ch: {h: v for h in range(1, 9)} for ch, v in bound.items()})
    monkeypatch.setitem(gate.E5H_ENDS, "frac", 0.05)  # ~79 starts in the fixture: 1 row is over 1 %
    return bound


def test_e5h_reads_pre_reset_position_and_excuses_a_boundary_end(flight, monkeypatch, e5h_bound):
    """T15 (A12 correction + rule): a replica-only success 1e-4 m outside the goal radius is excused; pos at the end
    step is the pre-reset position, and the row is dropped from vel/ang_vel/rpy and every later horizon."""
    monkeypatch.setattr(gate, "GpuSim", _ends_row_zero(goal_distance=CFG.goal_radius + 1e-4))
    r = gate.e5h(flight, horizon=8)
    assert r["pass"] is True
    m = r["metrics"]
    assert (m["ends.replica_only"], m["ends.excused"], m["ends.unexcused"]) == (1, 1, 0)
    assert "ends.replica_only" not in r["checks"]
    assert 9e-5 < m["ends.band"] < 1.1e-4
    assert m["pos.h3"] < e5h_bound["pos"] and m["vel.h3"] < e5h_bound["vel"] and m["pos.h8"] < e5h_bound["pos"]


def test_e5h_fails_an_end_far_from_the_boundary(flight, monkeypatch, e5h_bound):
    monkeypatch.setattr(gate, "GpuSim", _ends_row_zero(goal_distance=CFG.goal_radius - 0.01))
    r = gate.e5h(flight, horizon=8)
    assert r["pass"] is False
    assert r["checks"]["ends.unexcused"] is False
    assert r["metrics"]["pos.h3"] < e5h_bound["pos"]


def test_e5h_never_excuses_a_replica_only_truncation(flight, monkeypatch, e5h_bound):
    monkeypatch.setattr(gate, "GpuSim", _ends_row_zero(truncate=True))
    r = gate.e5h(flight, horizon=8)
    assert r["pass"] is False
    assert r["metrics"]["ends.unexcused"] == 1


def test_e5h_fails_excused_ends_above_one_percent(flight, monkeypatch, e5h_bound):
    monkeypatch.setitem(gate.E5H_ENDS, "frac", 0.01)
    monkeypatch.setattr(gate, "GpuSim", _ends_row_zero(goal_distance=CFG.goal_radius + 1e-4))
    r = gate.e5h(flight, horizon=8)
    assert r["metrics"]["ends.unexcused"] == 0
    assert r["checks"]["ends.excused"] is False and r["pass"] is False


def _bullet_ends_at(flight, d, cause):
    """flight cut after row d, with Bullet's log saying the episode ended there by `cause` (the replica, stepping
    the same actions, keeps flying: a Bullet-only end at h_b for every e5h_end window)."""
    log = {k: v[:d + 1].copy() for k, v in flight.items()}
    log["terminated"][d] = cause in ("collision", "success")
    log["truncated"][d] = cause == "truncation"
    log["collision"][d] = cause == "collision"
    log["success"][d] = cause == "success"
    return log


def _replica_reads(clearance=None, goal_distance=None):
    """GpuSim whose info reports every row's contact clearance (all control iterations) or goal distance as given."""
    class Reads(gate.GpuSim):
        def step(self, action):
            obs, pobs, reward, term, trunc, info = super().step(action)
            if clearance is not None:
                info["contact_clearance"] = torch.full_like(info["contact_clearance"], clearance)
            if goal_distance is not None:
                info["model_next_obs"][:, 41:44] = torch.as_tensor([goal_distance, 0.0, 0.0])
            return obs, pobs, reward, term, trunc, info
    return Reads


D = 60  # cut row: 53 e5h starts (k <= 52) and 8 e5h_end starts (h_b = 1..8); 0.14 * 53 < 8 <= 0.14 * 61


@pytest.mark.parametrize("cause,reads", [("collision", {"clearance": DELTA + 1e-4}),
                                         ("success", {"goal_distance": CFG.goal_radius - 1e-4})])
def test_e5h_excuses_a_bullet_only_end_near_the_boundary(flight, monkeypatch, e5h_bound, cause, reads):
    """A12 mirror case: Bullet ends at h_b, the replica does not; excused within E4's band of the boundary read on
    the replica, and the excused count is judged against 1 % of BOTH sample sets pooled."""
    monkeypatch.setitem(gate.E5H_ENDS, "frac", 0.14)
    monkeypatch.setattr(gate, "GpuSim", _replica_reads(**reads))
    r = gate.e5h(_bullet_ends_at(flight, D, cause), horizon=8)
    m = r["metrics"]
    assert (m["n"], m["n_end"]) == (D + 1 - 8, 8)
    assert (m["ends.bullet_only"], m["ends.replica_only"], m["ends.excused"], m["ends.unexcused"]) == (8, 0, 8, 0)
    assert 9e-5 < m["ends.band"] < 1.1e-4
    assert r["thresholds"]["ends.excused"] == 8
    assert r["pass"] is True


@pytest.mark.parametrize("cause,reads", [("collision", {"clearance": DELTA + 0.01}),
                                         ("success", {"goal_distance": CFG.goal_radius + 0.01}),
                                         ("truncation", {"clearance": DELTA})])
def test_e5h_fails_a_bullet_only_end_off_the_boundary(flight, monkeypatch, e5h_bound, cause, reads):
    monkeypatch.setitem(gate.E5H_ENDS, "frac", 0.14)
    monkeypatch.setattr(gate, "GpuSim", _replica_reads(**reads))
    r = gate.e5h(_bullet_ends_at(flight, D, cause), horizon=8)
    assert r["metrics"]["ends.unexcused"] == 8
    assert r["checks"]["ends.unexcused"] is False and r["pass"] is False


def test_e5h_end_windows_agree_on_the_logged_crash(flight, monkeypatch, e5h_bound):
    """The fixture's Bullet crash at its last row: 8 e5h_end windows, each replica ending with the same cause."""
    r = gate.e5h(flight, horizon=8)
    m = r["metrics"]
    assert m["n_end"] == 8
    assert (m["ends.bullet_only"], m["ends.replica_only"]) == (0, 0)
    assert r["pass"] is True


def test_e5h_a_different_end_cause_is_never_excused(flight, monkeypatch, e5h_bound):
    log = {k: v.copy() for k, v in flight.items()}
    d = len(log["pos"]) - 1
    log["collision"][d], log["success"][d] = False, True  # Bullet says success where the replica collides
    r = gate.e5h(log, horizon=8)
    assert r["metrics"]["ends.unexcused"] == 8 and r["pass"] is False


def test_e5h_end_set_is_split_on_its_own_tag(flight, monkeypatch, e5h_bound):
    ns = {}
    for half in ("calib", "test"):
        monkeypatch.setattr(gate, "SPLIT", half)
        ns[half] = gate.e5h(flight, horizon=8)["metrics"]["n_end"]
    assert ns == {"calib": 4, "test": 4}


# ------------------------------------------------------------------ E6
def course(outcome, gp, pos10):
    return {"outcome": outcome, "gp": gp, "pos10": np.asarray(pos10, dtype=np.float64)}


def run_bullet(policy, layout_ids):
    assert list(layout_ids) == [1, 2, 3]
    return policy.bullet


def run_gpusim(policy, layout_ids):
    assert list(layout_ids) == [1, 2, 3]
    return policy.gpusim


def test_e6_outcome_counting():
    a = SimpleNamespace(
        bullet=[course("success", 1.0, [0, 0, 1]), course("collision", 0.4, [1, 0, 1]), course("timeout", 0.1, [2, 0, 1])],
        gpusim=[course("success", 1.0, [0, 0, 1]), course("timeout", 0.4, [1.005, 0, 1]),
                course("timeout", 0.13, [2.02, 0, 1])])
    b = SimpleNamespace(
        bullet=[course("success", 1.0, [0, 0, 1])] * 3,
        gpusim=[course("success", 0.85, [0, 0, 1])] * 3)
    r = gate.e6({"A": a, "B": b}, [1, 2, 3], run_bullet=run_bullet, run_gpusim=run_gpusim)
    m, c = r["metrics"], r["checks"]
    assert m["A.outcome_agree"] == 2
    assert m["A.counts_bullet"] == {"success": 1, "collision": 1, "timeout": 1}
    assert m["A.counts_gpusim"] == {"success": 1, "collision": 0, "timeout": 2}
    assert abs(m["A.gp"] - 0.01) < 1e-12
    assert m["A.frac10"] == 2 / 3
    info = r["info"]
    assert info["A.gp"] is True
    assert c["A.frac10"] is False
    assert info["A.outcome_agree"] is False
    assert m["B.outcome_agree"] == 3
    assert abs(m["B.gp"] - 0.15) < 1e-12
    assert info["B.gp"] is False
    assert set(c) == {"A.frac10", "B.frac10"}  # A10: outcome/gp are reported, not gated
    assert r["pass"] is False


def test_e6_a10_outcome_and_gp_do_not_gate():
    ids = list(range(50))
    pol = SimpleNamespace(bullet=[course("collision", 0.3, [0, 0, 1])] * 50,
                          gpusim=[course("success", 1.0, [0.005, 0, 1])] * 50)
    r = gate.e6({"P": pol}, ids, run_bullet=lambda p, i: p.bullet, run_gpusim=lambda p, i: p.gpusim)
    assert r["info"] == {"P.outcome_agree": False, "P.gp": False}
    assert r["checks"] == {"P.frac10": True}
    assert r["pass"] is True
    lines = gate.report_lines({"E6": r})
    assert "E6.P.frac10 1 0.95 PASS" in lines
    assert "E6.P.outcome_agree 0 48 INFO(FAIL)" in lines
    assert "E6.P.gp 0.7 0.02 INFO(FAIL)" in lines


def test_e6_passes_on_matching_courses():
    ids = list(range(50))
    pol = SimpleNamespace(bullet=[course("success", 0.9, [0, 0, 1])] * 50,
                          gpusim=[course("success", 0.91, [0.005, 0, 1])] * 50)
    r = gate.e6({"P": pol}, ids, run_bullet=lambda p, i: p.bullet, run_gpusim=lambda p, i: p.gpusim)
    assert r["checks"] == {"P.frac10": True}
    assert r["info"] == {"P.outcome_agree": True, "P.gp": True}
    assert r["pass"] is True


# ------------------------------------------------------------------ Gate 3
def test_newcombe_ci_known_values():
    lo, hi = gate.newcombe_ci(56, 70, 48, 80)
    assert round(lo, 4) == 0.0524 and round(hi, 4) == 0.3339  # Newcombe (1998) Table II, method 10
    lo, hi = gate.newcombe_ci(10, 100, 10, 100)
    assert lo < 0.0 < hi
    lo, hi = gate.newcombe_ci(40, 100, 10, 100)
    assert lo > 0.0


def test_gate3_counts_outcomes():
    b = ["success", "collision", "timeout"]
    g = ["success", "success", "timeout"]
    r = gate.gate3([5, 6, 7], run_bullet=lambda ids: b, run_gpusim=lambda ids: g)
    m = r["metrics"]
    assert m["n"] == 3
    assert m["differ"] == 1
    assert m["counts_bullet"] == {"success": 1, "collision": 1, "timeout": 1}
    assert m["counts_gpusim"] == {"success": 2, "collision": 0, "timeout": 1}
    assert m["success_ci"] == list(gate.newcombe_ci(1, 3, 2, 3))
    assert r["pass"] is True  # 3 courses: every CI is wide and contains 0
    r = gate.gate3(list(range(100)), run_bullet=lambda ids: ["success"] * 100,
                   run_gpusim=lambda ids: ["collision"] * 60 + ["success"] * 40)
    assert r["metrics"]["differ"] == 60
    assert r["checks"]["success_ci"] is False and r["checks"]["collision_ci"] is False
    assert r["checks"]["timeout_ci"] is True
    assert r["pass"] is False


def test_pilot_shim_matches_the_env(pool):
    from dreamnav.data import PathPilot
    from dreamnav.env import DreamNavEnv
    from dreamnav.gpusim.sim import GpuSim

    env = DreamNavEnv(CFG)
    obs, _ = env.reset(options={"layout_seed": LAYOUT})
    sim = GpuSim(pool, n_envs=1, device="cpu", subgoal=False)
    sobs, _ = sim.reset(torch.tensor([0]))
    shim = gate.PilotShim(sim, 0, CFG)
    assert shim._state().shape == (16,)
    assert np.allclose(shim._state(), env._state()[:16], atol=1e-12)
    assert shim.goal_index == env.goal_index
    assert len(shim.paths) == len(env.paths) and all(np.array_equal(a, b) for a, b in zip(shim.paths, env.paths))
    assert np.array_equal(shim.goals, env.goals)
    a_env = PathPilot(env).action(obs)
    a_sim = PathPilot(shim).action(sobs[0].numpy())
    assert np.allclose(a_env, a_sim, atol=1e-5)
    action = np.array([0.5, 0.2, 0.1, 0.3], dtype=np.float32)
    for _ in range(3):
        env.step(action)
        sim.step(torch.tensor(action)[None])
    s_env, s_sim = env._state()[:16], shim._state()
    assert np.abs(s_env[7:16]).min() > 1e-4  # rpy, vel and ang_vel all moving: a channel swap would show
    assert np.allclose(s_sim, s_env, atol=1e-5)
    env.close()


# ------------------------------------------------------------------ throughput, main
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_throughput_runs_both_dtypes(pool, dtype, monkeypatch):
    monkeypatch.setattr(gate.shutil, "which", lambda name: None)
    r = gate.throughput(n_envs=8, steps=3, dtype=dtype, device="cpu", pool=pool)
    assert r["transitions_per_s"] > 0
    assert r["gpu_util_samples"] == []
    assert r["peak_mem_gb"] == 0.0


def test_main_prints_threshold_lines(tmp_path, capsys):
    bc, bh = _one(LAYOUT)[4:6]
    rows = 10
    pos = np.tile([-1.0, 0.0, 1.2], (rows, 1)) + np.linspace(0, 0.5, rows)[:, None] * [1, 0, 0]
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (rows, 1))
    obs = np.zeros((rows, 44), dtype=np.float32)
    obs[:, :32] = gate.replica_lidar(pos, quat, np.full(rows, LAYOUT), {LAYOUT: (bc, bh)})
    path = tmp_path / "log.npz"
    save_log(path, {"layout_id": np.full(rows, LAYOUT), "next_pos": pos, "next_quat": quat, "next_obs": obs})
    out = tmp_path / "gate" / "float64.json"
    gate.main(["--log", str(path), "--out", str(out), "--dtype", "float64", "--device", "cpu", "--gates", "e3"])
    lines = [x for x in capsys.readouterr().out.splitlines() if x.strip()]
    want = {"E3.tier1": 0.99, "E3.tier2": 0.999, "E3.gross": 5e-4, "E3.nontangent": 0.0, "E3.n_rays": 1.0}
    assert sorted(x.split()[0] for x in lines) == sorted(want)
    for line in lines:
        name, _value, threshold, verdict = line.split()
        assert float(threshold) == want[name]
        assert verdict == "PASS"
    assert json.loads(out.read_text())["E3"]["pass"] is True


def test_gate_sh_runs_the_module():
    text = (REPO / "scripts" / "p12r" / "gate.sh").read_text()
    assert "scripts/p12r/header.inc" in text
    assert "-m dreamnav.gpusim.gate" in text
    assert "--dtype $D" in text and "--log $R12R/gate-ref/log.npz" in text


def test_e5_coll_rule_excuses_only_e4_band_contact_disagreements():
    # E5 amendment (2026-12-04, user, made after E5's result was seen): reuse E4's band and agreement limit
    d = gate.geometry.DELTA
    band = gate.THRESHOLDS["E4"]["band"]
    #              row0 agree   row1 bullet-only, in band   row2 bullet-only, out of band   row3 success-only
    ref = {"collision": np.array([1, 1, 1, 0]), "terminated": np.array([1, 1, 1, 1]),
           "success": np.array([0, 0, 0, 1]), "aviary_steps": np.array([3, 6, 2, 6])}
    got = {"collision": np.array([1, 0, 0, 0]), "terminated": np.array([1, 0, 0, 0]),
           "success": np.array([0, 0, 0, 0]), "collision_iter": np.array([2, -1, -1, -1])}
    cl = np.full((4, 6), 0.05)
    cl[0, 2] = d - 0.01
    cl[1, 5] = d + 0.6 * band  # row 29-like: replica just above delta at Bullet's crash iteration
    cl[2, 1] = d + 1.5 * band
    out = gate.e5_coll_disagreements(ref, got, cl)
    assert out["excused"].tolist() == [False, True, False, False]
    assert out["unexcused"].tolist() == [False, False, True, True]
    assert abs(out["band"] - 0.6 * band) < 1e-12
    # replica collides first (earlier than Bullet): judged on the replica's own iteration
    got2 = {k: v.copy() for k, v in got.items()}
    got2["collision"][1], got2["terminated"][1], got2["collision_iter"][1] = 1, 1, 3
    cl[1, 3] = d - 0.2 * band
    out2 = gate.e5_coll_disagreements(ref, got2, cl)
    assert bool(out2["excused"][1]) and abs(out2["band"] - 0.2 * band) < 1e-12


# ------------------------------------------------------------------ T15 fp32 tolerances: split, tap, overrides
def test_half_split_disjoint_complete_deterministic(monkeypatch):
    monkeypatch.setattr(gate, "SPLIT", None)
    assert gate._half(7, "x").tolist() == list(range(7))
    monkeypatch.setattr(gate, "SPLIT", "calib")
    a = gate._half(101, "e2")
    assert (np.diff(a) > 0).all() and len(a) == 50
    assert gate._half(101, "e2").tolist() == a.tolist()
    monkeypatch.setattr(gate, "SPLIT", "test")
    b = gate._half(101, "e2")
    assert len(b) == 51 and not set(a.tolist()) & set(b.tolist())
    assert sorted(a.tolist() + b.tolist()) == list(range(101))
    assert gate._half(101, "e3").tolist() != b.tolist()  # each sample set has its own permutation
    monkeypatch.setattr(gate, "SPLIT", "bogus")
    with pytest.raises(ValueError):
        gate._half(5, "x")


def test_tap_records_only_when_set(monkeypatch):
    monkeypatch.setattr(gate, "TAP", None)
    gate._tap("a", [1.0])
    tap = {}
    monkeypatch.setattr(gate, "TAP", tap)
    gate._tap("a", np.array([1, 2], dtype=np.float32))
    assert tap["a"].dtype == np.float64 and tap["a"].tolist() == [1.0, 2.0]


def test_apply_thresholds_deep_merges_and_rejects_unknown(monkeypatch):
    import copy
    monkeypatch.setattr(gate, "THRESHOLDS", copy.deepcopy(gate.THRESHOLDS))
    gate.apply_thresholds({"E2": {"strict": {"pos": 3e-6}}, "E3": {"tier1": [2e-4, 0.99]}})
    assert gate.THRESHOLDS["E2"]["strict"]["pos"] == 3e-6
    assert gate.THRESHOLDS["E2"]["strict"]["vel"] == 1e-8  # untouched sibling
    assert tuple(gate.THRESHOLDS["E3"]["tier1"]) == (2e-4, 0.99)
    with pytest.raises(KeyError):
        gate.apply_thresholds({"E2": {"strict": {"posx": 1.0}}})


def test_e1_split_halves_partition_samples_and_tap(monkeypatch):
    strata = {"nominal": strata_states("nominal", 9, 0, build_pool([LAYOUT]))}
    tap = {}
    monkeypatch.setattr(gate, "TAP", tap)
    ns = {}
    for half in ("calib", "test"):
        monkeypatch.setattr(gate, "SPLIT", half)
        ns[half] = gate.e1(None, strata)["metrics"]["n"]
        assert tap["e1.rpm"].shape == (ns[half], 4)
    assert ns["calib"] + ns["test"] == 9 and ns["calib"] == 4


def test_half_required_count_matches_half_size(monkeypatch):
    # T15 fix: E5's minimum sample counts (n_free 1000, n_coll 100) are per full set; under --half the required
    # count is the size of that half of the nominal count, so a full log split in two still meets it.
    for half, n, want in ((None, 1000, 1000), ("calib", 1000, 500), ("test", 1000, 500),
                          ("calib", 101, 50), ("test", 101, 51)):
        monkeypatch.setattr(gate, "SPLIT", half)
        assert gate._half_n(n) == want
        assert gate._half_n(n) == len(gate._half(n, "any"))


def test_e5h_compares_pos_at_a_bullet_success_end(flight, monkeypatch, e5h_bound):
    """Only a Bullet COLLISION row skips the h_b comparison (spec P1.2); a success row's terminal pos is compared."""
    monkeypatch.setitem(gate.E5H_ENDS, "frac", 0.14)
    monkeypatch.setattr(gate, "GpuSim", _replica_reads(goal_distance=CFG.goal_radius - 1e-4))
    log = _bullet_ends_at(flight, D, "success")
    log["next_pos"][D] += [10 * e5h_bound["pos"], 0.0, 0.0]
    r = gate.e5h(log, horizon=8)
    assert r["metrics"]["pos.h1"] >= 9 * e5h_bound["pos"] and r["pass"] is False


def test_e5h_end_windows_stay_inside_their_episode(flight, e5h_bound):
    """A 3-row second episode adds only h_b = 1..3 windows: none reaches back into episode 0."""
    tail = {k: v[-3:].copy() for k, v in flight.items()}
    tail["episode"][:] = flight["episode"][-1] + 1
    log = {k: np.concatenate([flight[k], tail[k]]) for k in flight}
    r = gate.e5h(log, horizon=8)
    assert (r["metrics"]["n"], r["metrics"]["n_end"]) == (len(flight["pos"]) - 8, 8 + 3)
