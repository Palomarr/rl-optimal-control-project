import json
import math

import numpy as np
import pytest
from scipy.optimize import nnls

from dreamnav.config import EnvConfig
from dreamnav.env import lidar_directions
from dreamnav import veto as V

TABLE = {"forward": np.array([[0.4, 0.05], [0.8, 0.15]]), "sideways": np.array([[0.4, 0.06], [0.8, 0.14]]),
         "diagonal": np.array([[1.0, 0.16]])}
FACING = [0, 8, 16, 24]


def obs(yaw=0.0, velocity=(0.0, 0.0, 0.0), near=(), value=0.2):
    o = np.zeros(44, dtype=np.float32)
    o[:32] = 5.0
    o[list(near)] = value
    o[32:35] = velocity
    o[37] = yaw
    return o


def test_load_stop_table_validates(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({k: v.tolist() for k, v in TABLE.items()} | {"source": "x"}))
    assert V.load_stop_table(good)["forward"].tolist() == [[0.4, 0.05], [0.8, 0.15]]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"forward": [[0.8, 0.1], [0.4, 0.05]], "sideways": [[0.4, 0.1]], "diagonal": [[1, 0.1]]}))
    with pytest.raises(ValueError, match="bad.json"):
        V.load_stop_table(bad)
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"forward": [[0.4, 0.1]], "sideways": [[0.4, 0.1]]}))
    with pytest.raises(ValueError, match="missing.json"):
        V.load_stop_table(missing)


def test_stopping_distance_is_max_over_directions_and_extends_the_last_slope():
    # above each direction's top point the last segment's slope continues (spec amendment 2026-11-29):
    # at 2.0 forward 0.15 + 1.2 * 0.25, sideways 0.14 + 1.2 * 0.2, diagonal (one point, slope from 0) 0.32
    assert V.stopping_distance(np.array([0.0, 0.4, 1.0, 2.0]), TABLE) == pytest.approx([0.0, 0.064, 0.2, 0.45])
    falling = {d: np.array([[0.4, 0.1], [0.8, 0.08]]) for d in ("forward", "sideways", "diagonal")}
    assert V.stopping_distance(np.array([0.8, 2.0]), falling) == pytest.approx([0.08, 0.08])   # never below the top
    assert V.keep_out(np.array([0.4]), TABLE, 0.057) == pytest.approx([0.062 + 0.064 + 0.04 + 0.057])


def test_smallest_keep_out_clears_the_lidar_blind_zone():
    # rays start 0.09 m from the centre and miss a surface closer than that (results.md T0)
    assert V.keep_out(np.array([0.0]), TABLE) == pytest.approx([0.062 + 0.057])
    assert V.keep_out(np.array([0.0]), TABLE)[0] > 0.09


def test_project_cone_is_the_exact_projection():
    rng = np.random.default_rng(0)
    directions = lidar_directions()
    for _ in range(200):
        rays = directions[rng.choice(32, size=rng.integers(1, 6), replace=False)]
        u = rng.normal(size=3)
        projected = V.project_cone(u, rays)
        assert (rays @ projected <= 1e-9).all()
        assert (u - projected) @ projected == pytest.approx(0.0, abs=1e-9)
        assert nnls(rays.T, u - projected)[1] == pytest.approx(0.0, abs=1e-7)
    assert V.project_cone(np.array([1.0, 2.0, 3.0]), np.zeros((0, 3))).tolist() == [1.0, 2.0, 3.0]


def test_two_constraint_case_differs_from_a_sequential_pass():
    rays = lidar_directions()[[16, 17]]
    u = np.array([0.8, 0.2, 0.0])
    projected = V.project_cone(u, rays)
    assert (rays @ projected <= 1e-9).all()
    sequential = u.copy()
    for ray in rays:
        sequential = sequential - max(0.0, ray @ sequential) * ray
    assert not np.allclose(projected, sequential, atol=1e-6)


def test_wall_ahead_stops_forward_command_and_keeps_lateral_and_yaw():
    config = EnvConfig(scenario="challenge")
    action, record = V.veto(np.array([1.0, 0.0, 0.0, 0.5], dtype=np.float32), obs(near=FACING), TABLE, config)
    assert action == pytest.approx([0.0, 0.0, 0.0, 0.5], abs=1e-6)
    assert record == {"firing": 4, "changed": True}
    action, _ = V.veto(np.array([1.0, 0.3, 0.0, 0.0], dtype=np.float32), obs(near=FACING), TABLE, config)
    assert action == pytest.approx([0.0, 0.3, 0.0, 0.0], abs=1e-6)


def test_heading_rotation_both_ways():
    config = EnvConfig(scenario="challenge")
    yawed = obs(yaw=math.pi / 2, near=FACING)
    action, record = V.veto(np.array([1.0, 0.3, 0.0, 0.0], dtype=np.float32), yawed, TABLE, config)
    assert action == pytest.approx([0.0, 0.3, 0.0, 0.0], abs=1e-5)
    assert record["changed"]


def test_world_rays_match_rule_py_at_roll_and_pitch():
    import pybullet as p
    o = obs()
    o[35:38] = [0.2, -0.1, 0.7]
    rotation = np.asarray(p.getMatrixFromQuaternion(p.getQuaternionFromEuler([0.2, -0.1, 0.7]))).reshape(3, 3)
    assert V.world_rays(o) == pytest.approx(lidar_directions() @ rotation.T, abs=1e-6)


def test_yawed_measured_velocity_fires_in_the_world_frame():
    config = EnvConfig(scenario="challenge")
    moving = obs(yaw=math.pi / 2, velocity=(0.0, 0.8, 0.0), near=FACING)
    moving[35:38] = [0.0, 0.0, math.pi / 2]
    action, record = V.veto(np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32), moving, TABLE, config)
    assert record["firing"] == 4 and not record["changed"]


def test_uniform_rescale_after_projection():
    config = EnvConfig(scenario="challenge")
    near = obs(near=[0], value=0.1)
    action, record = V.veto(np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32), near, TABLE, config)
    assert record["firing"] == 1
    assert action == pytest.approx([0.5, 0.0, 1.0, 0.0], abs=1e-5)
    world = np.array([action[0] * 0.8, action[1] * 0.8, action[2] * 0.4])
    assert lidar_directions()[0] @ world <= 1e-6    # float32 action: 1e-9 is below its precision


def test_zero_closing_does_not_fire_and_velocity_alone_fires_without_change():
    config = EnvConfig(scenario="challenge")
    behind = obs(near=[4, 12, 20, 28], value=0.1)
    action, record = V.veto(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), behind, TABLE, config)
    assert record == {"firing": 0, "changed": False}
    moving = obs(velocity=(0.8, 0.0, 0.0), near=FACING)
    action, record = V.veto(np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32), moving, TABLE, config)
    assert record["firing"] == 4 and not record["changed"]
    assert action == pytest.approx([-1.0, 0.0, 0.0, 0.0])


def test_far_wall_and_non_finite_pass_through():
    config = EnvConfig(scenario="challenge")
    action, record = V.veto(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), obs(near=FACING, value=1.0), TABLE, config)
    assert record == {"firing": 0, "changed": False}
    bad = obs(near=FACING)
    bad[40] = np.nan
    action, record = V.veto(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), bad, TABLE, config)
    assert record == {"firing": 0, "changed": False} and action[0] == 1.0
    assert action.dtype == np.float32
