"""Live smoke 1: every id 1410000-1410149 generates a challenge course with a route. No flight."""
from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv

env = DreamNavEnv(EnvConfig(scenario="challenge"))
good = 0
for layout in range(1410000, 1410150):
    env.reset(seed=layout)
    assert env.layout_id == layout + 1, (env.layout_id, layout)
    assert env.paths is not None and len(env.paths) > 0, layout
    good += 1
env.close()
print(f"{good}/150 generate with a route")
