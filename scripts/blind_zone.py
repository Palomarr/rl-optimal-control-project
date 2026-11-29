"""Read the four facing lidar rays at a chosen distance in front of the wall."""

import argparse
import json
import sys

import pybullet as p

from dreamnav.config import EnvConfig
from dreamnav.env import DreamNavEnv

WALL_FACE = 3.94
FACING = (0, 8, 16, 24)  # az 0 rays, elevations -45, -15, 15, 45


def facing_ranges(distance):
    env = DreamNavEnv(EnvConfig(scenario="empty"))
    try:
        env.reset(seed=900_601)
        p.resetBasePositionAndOrientation(env.drone, [WALL_FACE - distance, 0.0, 1.2], [0, 0, 0, 1],
                                          physicsClientId=env.client)
        env.aviary._updateAndStoreKinematicInformation()
        obs = env._observation()
        p.performCollisionDetection(physicsClientId=env.client)
        collision = bool(p.getContactPoints(bodyA=env.drone, physicsClientId=env.client))
        return {"distance": float(distance), "ranges": [float(x) for x in obs[list(FACING)]], "collision": collision}
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", nargs="+", type=float, default=[0.12, 0.075])
    args = parser.parse_args(argv)
    print(json.dumps([facing_ranges(d) for d in args.distances], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
