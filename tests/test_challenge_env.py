import numpy as np, pybullet as p, pytest
from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv
from dreamnav.layouts import box_distance_xy, challenge_layout

CFG = EnvConfig(scenario="challenge")

def test_challenge_needs_three_waypoints():
    with pytest.raises(ValueError):
        EnvConfig(scenario="challenge", waypoints=2)

def test_reused_env_spawns_at_each_layout_start():          # G3
    env = DreamNavEnv(CFG)
    try:
        for seed in (1_000_003, 1_000_004, 1_000_005):
            _, info = env.reset(seed=seed)
            assert np.allclose(info["position"], challenge_layout(seed)["start"], atol=1e-6)
            assert np.allclose(env.start, challenge_layout(seed)["start"])
    finally:
        env.close()

def test_reused_env_matches_fresh_env():                    # G3
    a, b = DreamNavEnv(CFG), DreamNavEnv(CFG)
    try:
        a.reset(seed=1_000_001)
        obs_a, _ = a.reset(seed=1_000_002); obs_b, _ = b.reset(seed=1_000_002)
        assert np.array_equal(obs_a, obs_b)
        for _ in range(5):
            step_a = a.step(np.array([.5, 0, 0, 0], np.float32)); step_b = b.step(np.array([.5, 0, 0, 0], np.float32))
            assert np.array_equal(step_a[0], step_b[0])
    finally:
        a.close(); b.close()

def test_hover_at_start_is_collision_free():
    env = DreamNavEnv(CFG)
    try:
        for seed in range(1_000_000, 1_000_010):
            env.reset(seed=seed)
            assert env.gates.shape[1] == 3 and len(env.paths) == 3
            for _ in range(10):
                _, _, terminated, _, info = env.step(np.zeros(4, np.float32))
                assert not terminated and not info["collision"]
    finally:
        env.close()

def test_layout_boxes_exist_in_the_simulator():
    env = DreamNavEnv(CFG)
    try:
        seed = next(s for s in range(1_000_000, 1_000_200) if len(challenge_layout(s)["gates"]))
        L = challenge_layout(seed); env.reset(seed=seed)
        assert len(env.obstacles) == len(L["boxes"])
        assert all(np.array_equal(c, lc) and np.array_equal(h, lh) for (c, h), (lc, lh) in zip(env.obstacles, L["boxes"]))
        gx, c, g = L["gates"][0]; y = c + g / 2 + .1
        hit = p.rayTest([gx - .5, y, 2.9], [gx + .5, y, 2.9], physicsClientId=env.client)[0]
        assert hit[0] >= 0 and abs(hit[3][0] - (gx - .06)) < 1e-3        # the wall piece is a real body
    finally:
        env.close()

def narrow_seed():
    # A narrow room whose start has a clear lateral run to the nearer side wall.
    for s in range(1_000_000, 1_000_400):
        L = challenge_layout(s); W = L["room"][1]; x, y = L["start"][:2]; sign = 1 if y >= 0 else -1
        ys = np.arange(y, sign * W, sign * .05)
        if W < 2.3 and all(box_distance_xy((x, yy), c, h) > .35 for yy in ys for c, h in L["boxes"]):
            return s, sign
    raise AssertionError("no narrow seed")

def test_side_wall_body_follows_room_width():
    env = DreamNavEnv(CFG)
    try:
        seed, _ = narrow_seed(); env.reset(seed=seed); W = env.room[1]
        hit = p.rayTest([-3.8, 0, 2.9], [-3.8, 4, 2.9], physicsClientId=env.client)[0]
        assert abs(hit[3][1] - (W - .06)) < 1e-3
    finally:
        env.close()

def test_out_of_bounds_follows_room_width(monkeypatch):
    env = DreamNavEnv(CFG)
    try:
        seed, sign = narrow_seed(); env.reset(seed=seed); W = env.room[1]; x, _, z = env.start
        monkeypatch.setattr(p, "getContactPoints", lambda **kwargs: ())    # isolate the bounds test
        # The wall body stops the drone before its centre reaches the bounds line, so make the
        # drone pass through bodies and place it.
        p.setCollisionFilterGroupMask(env.drone, -1, 0, 0, physicsClientId=env.client)
        def place(y):
            p.resetBasePositionAndOrientation(env.drone, [x, y, z], [0, 0, 0, 1], physicsClientId=env.client)
            return env.step(np.zeros(4, np.float32))
        _, _, terminated, _, info = place(sign * (W - .3))
        assert not terminated and not info["collision"]
        _, _, terminated, _, info = place(sign * (W - .02))
        assert terminated and info["collision"] and abs(info["position"][1]) < 2.96
    finally:
        env.close()

def test_sparse_room_attributes_unchanged():
    env = DreamNavEnv(EnvConfig())
    try:
        env.reset(seed=3)
        assert np.array_equal(env.room, [4.0, 3.0, 3.0]) and env.gates.shape == (0, 3) and env.paths is None
        assert np.allclose(env.start, [-3.35, 0, 1.2]) and len(env.obstacles) == 6
    finally:
        env.close()
