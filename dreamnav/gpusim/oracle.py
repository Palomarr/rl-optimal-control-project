"""PyBullet reference oracle for the gpusim replica. Test-only: no gpusim module imports this."""
import contextlib
import io

import numpy as np
import pybullet as p
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel

from dreamnav.gpusim.constants import MAX_RPM


class _OraclePID(DSLPIDControl):
    """DSLPIDControl that is also callable as the oracle's `pid(...)` (the plan uses `oracle.pid` for both)."""

    def __call__(self, pos, quat, vel, ang_vel, last_rpy, integral_rpy_e, integral_pos_e,
                 target_vel, target_yaw, target_yaw_rate):
        self.last_rpy = np.array(last_rpy, dtype=np.float64)          # copies, never aliases of the caller's arrays
        self.integral_rpy_e = np.array(integral_rpy_e, dtype=np.float64)
        self.integral_pos_e = np.array(integral_pos_e, dtype=np.float64)
        pos = np.asarray(pos, dtype=np.float64)
        rpm = self.computeControl(1 / 60, pos, np.asarray(quat, dtype=np.float64),
                                  np.asarray(vel, dtype=np.float64), np.asarray(ang_vel, dtype=np.float64),
                                  target_pos=pos, target_vel=np.asarray(target_vel, dtype=np.float64),
                                  target_rpy=np.array([0.0, 0.0, target_yaw]),
                                  target_rpy_rates=np.array([0.0, 0.0, target_yaw_rate]))[0]
        # the members AFTER the call (computeControl updates them)
        return (np.array(rpm, dtype=np.float64), np.array(self.last_rpy, dtype=np.float64),
                np.array(self.integral_rpy_e, dtype=np.float64), np.array(self.integral_pos_e, dtype=np.float64))


class BulletOracle:
    def __init__(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.aviary = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1, pyb_freq=240, ctrl_freq=60, gui=False)
            self.pid = _OraclePID(drone_model=DroneModel.CF2X)
        self.drone = int(self.aviary.getDroneIds()[0])
        self._boxes = []

    @property
    def client(self):
        return self.aviary.getPyBulletClient()

    def set_body(self, pos, quat, vel, ang_vel):
        p.resetBasePositionAndOrientation(self.drone, list(map(float, pos)), list(map(float, quat)), physicsClientId=self.client)
        p.resetBaseVelocity(self.drone, list(map(float, vel)), list(map(float, ang_vel)), physicsClientId=self.client)
        self.aviary._updateAndStoreKinematicInformation()

    def _read(self):
        pos, quat = p.getBasePositionAndOrientation(self.drone, physicsClientId=self.client)
        vel, ang_vel = p.getBaseVelocity(self.drone, physicsClientId=self.client)
        return {"pos": np.array(pos, dtype=np.float64), "quat": np.array(quat, dtype=np.float64),
                "vel": np.array(vel, dtype=np.float64), "ang_vel": np.array(ang_vel, dtype=np.float64)}

    def physics_step(self, rpm):
        self.aviary._physics(np.clip(np.asarray(rpm, dtype=np.float64), 0, MAX_RPM), 0)
        p.stepSimulation(physicsClientId=self.client)
        self.aviary._updateAndStoreKinematicInformation()
        return self._read()

    def add_boxes(self, boxes):
        # boxes: list of (center[3], half_extents[3]); static (mass 0) collision-only boxes
        for center, half in boxes:
            shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=list(map(float, half)), physicsClientId=self.client)
            self._boxes.append(p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
                                                 basePosition=list(map(float, center)), physicsClientId=self.client))

    def clear_boxes(self):
        for b in self._boxes:
            p.removeBody(b, physicsClientId=self.client)
        self._boxes = []

    def rays(self, origins, ends):
        # rayTestBatch accepts at most 16384 rays per call: chunk.
        origins = np.asarray(origins, dtype=np.float64); ends = np.asarray(ends, dtype=np.float64)
        frac = np.empty(len(origins), dtype=np.float64); obj = np.empty(len(origins), dtype=np.int64)
        for s in range(0, len(origins), 16384):
            res = p.rayTestBatch(origins[s:s + 16384].tolist(), ends[s:s + 16384].tolist(), physicsClientId=self.client)
            for k, r in enumerate(res):
                obj[s + k] = r[0]; frac[s + k] = r[2]
        return frac, obj

    def contact(self, pos, quat):
        self.set_body(pos, quat, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        p.performCollisionDetection(physicsClientId=self.client)
        return bool(p.getContactPoints(bodyA=self.drone, physicsClientId=self.client))

    def closest_distance(self, pos, quat, max_dist=0.02):
        self.set_body(pos, quat, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        best = max_dist
        for b in [self.aviary.PLANE_ID] + self._boxes:      # every static body: the plane and the added boxes
            for c in p.getClosestPoints(bodyA=self.drone, bodyB=b, distance=max_dist, physicsClientId=self.client):
                best = min(best, c[8])
        return float(best)

    def close(self):
        self.aviary.close()
