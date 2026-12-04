# Task: phase 12r T2 — `dreamnav/gpusim/constants.py` + `dreamnav/gpusim/oracle.py`

Create exactly TWO new files: `dreamnav/gpusim/constants.py` and `dreamnav/gpusim/oracle.py`.
Touch only those two. Do not create, edit or delete any other file (no scratch files, no patch files in the
project). Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`, `.claude/`, `dreamnav/gpusim/__init__.py`,
`dreamnav/gpusim/rotations.py`. Do not run pytest (pybullet, gym_pybullet_drones, numpy and torch are not
installed in your sandbox); do not install anything. Use LF line endings. Module docstring on line 1 of each
file. No `print`.

The red test file is `tests/test_gpusim_oracle.py` (already in the tree; do not edit it). It must pass
(6 tests) after your change; the reviewer runs it. You may read it once; you need no other file.

**HOW TO WORK.** Every value and call you need is written out below; this is transcription, not derivation.
Do NOT explore the repo. Keep your thinking before the first write under ~1000 tokens.
1. Your FIRST tool call is `write` of the complete `dreamnav/gpusim/constants.py`.
2. Your SECOND tool call is `write` of the complete `dreamnav/gpusim/oracle.py`.
3. Then run `python3 -c "import ast; [ast.parse(open(f).read()) for f in ('dreamnav/gpusim/constants.py','dreamnav/gpusim/oracle.py')]"`
   to check syntax, fix if needed, and stop.

## File 1: `dreamnav/gpusim/constants.py`

Pure literals. **No imports at all** (not numpy, not math, not pybullet): this module must import with
pybullet and gym_pybullet_drones absent. Vectors and matrices are tuples of floats (nested tuples for the
matrix). Write every number exactly as given here.

```
M = 0.027
J = (1.4e-05, 1.4e-05, 2.17e-05)
KF = 3.16e-10
KM = 7.94e-12
GRAVITY_ACC = 9.8
PHYS_DT = 1 / 240
PHYS_PER_CTRL = 4
CTRL_PER_NAV = 6
CTRL_DT = 1 / 60
MAX_RPM = 21702.64377525105
PROP_POS = ((0.028, -0.028, 0.0), (-0.028, -0.028, 0.0), (-0.028, 0.028, 0.0), (0.028, 0.028, 0.0))
YAW_TORQUE_SIGN = (-1, 1, -1, 1)
DAMP_LIN_K1 = 0.04
DAMP_LIN_K2 = 0.04
DAMP_ANG_K1 = 0.04
DAMP_ANG_K2 = 0.04
CYL_RADIUS = 0.06
CYL_HALF_LEN = 0.0125
LIDAR_START = 0.09
LIDAR_RANGE = 5.0
P_COEFF_FOR = (0.4, 0.4, 1.25)
I_COEFF_FOR = (0.05, 0.05, 0.05)
D_COEFF_FOR = (0.2, 0.2, 0.5)
P_COEFF_TOR = (70000.0, 70000.0, 60000.0)
I_COEFF_TOR = (0.0, 0.0, 500.0)
D_COEFF_TOR = (20000.0, 20000.0, 12000.0)
PWM2RPM_SCALE = 0.2685
PWM2RPM_CONST = 4070.3
MIN_PWM = 20000
MAX_PWM = 65535
MIXER_MATRIX = ((-0.5, -0.5, -1.0), (-0.5, 0.5, 1.0), (0.5, 0.5, -1.0), (0.5, -0.5, 1.0))
GRAVITY = 0.2646
```
Add a one-line comment above `MAX_RPM` (`# BaseAviary.__init__ value, pasted at full precision`), above
`PROP_POS` (`# getDynamicsInfo(drone, link)[3], links 0..3`), above `P_COEFF_FOR` (`# DSLPIDControl.__init__ (CF2X)`)
and above `GRAVITY` (`# M * g as DSLPIDControl uses it`). No other content.

## File 2: `dreamnav/gpusim/oracle.py`

Imports (exactly these): `contextlib`, `io`, `numpy as np`, `pybullet as p`,
`from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl`,
`from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary`,
`from gym_pybullet_drones.utils.enums import DroneModel`,
`from dreamnav.gpusim.constants import MAX_RPM`.

Docstring: "PyBullet reference oracle for the gpusim replica. Test-only: no gpusim module imports this."

`class BulletOracle:` with these members, in this order. `cid` below means `self.client`.

```python
def __init__(self):
    with contextlib.redirect_stdout(io.StringIO()):
        self.aviary = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1, pyb_freq=240, ctrl_freq=60, gui=False)
        self.pid = DSLPIDControl(drone_model=DroneModel.CF2X)
    self.drone = int(self.aviary.getDroneIds()[0])
    self._boxes = []

@property
def client(self):
    return self.aviary.getPyBulletClient()

def set_body(self, pos, quat, vel, ang_vel):
    p.resetBasePositionAndOrientation(self.drone, list(map(float, pos)), list(map(float, quat)), physicsClientId=cid)
    p.resetBaseVelocity(self.drone, list(map(float, vel)), list(map(float, ang_vel)), physicsClientId=cid)
    self.aviary._updateAndStoreKinematicInformation()

def _read(self):
    pos, quat = p.getBasePositionAndOrientation(self.drone, physicsClientId=cid)
    vel, ang_vel = p.getBaseVelocity(self.drone, physicsClientId=cid)
    return dict(pos=np.array(pos, dtype=np.float64), quat=np.array(quat, dtype=np.float64),
                vel=np.array(vel, dtype=np.float64), ang_vel=np.array(ang_vel, dtype=np.float64))

def physics_step(self, rpm):
    self.aviary._physics(np.clip(np.asarray(rpm, dtype=np.float64), 0, MAX_RPM), 0)
    p.stepSimulation(physicsClientId=cid)
    self.aviary._updateAndStoreKinematicInformation()
    return self._read()

def pid(self, pos, quat, vel, ang_vel, last_rpy, integral_rpy_e, integral_pos_e,
        target_vel, target_yaw, target_yaw_rate):
    self.pid.last_rpy = np.array(last_rpy, dtype=np.float64)          # copies, never aliases of the caller's arrays
    self.pid.integral_rpy_e = np.array(integral_rpy_e, dtype=np.float64)
    self.pid.integral_pos_e = np.array(integral_pos_e, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    rpm = self.pid.computeControl(1 / 60, pos, np.asarray(quat, dtype=np.float64),
                                  np.asarray(vel, dtype=np.float64), np.asarray(ang_vel, dtype=np.float64),
                                  target_pos=pos, target_vel=np.asarray(target_vel, dtype=np.float64),
                                  target_rpy=np.array([0.0, 0.0, target_yaw]),
                                  target_rpy_rates=np.array([0.0, 0.0, target_yaw_rate]))[0]
    # the members AFTER the call (computeControl updates them)
    return (np.array(rpm, dtype=np.float64), np.array(self.pid.last_rpy, dtype=np.float64),
            np.array(self.pid.integral_rpy_e, dtype=np.float64), np.array(self.pid.integral_pos_e, dtype=np.float64))

def add_boxes(self, boxes):
    # boxes: list of (center[3], half_extents[3]); static (mass 0) collision-only boxes
    for center, half in boxes:
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=list(map(float, half)), physicsClientId=cid)
        self._boxes.append(p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
                                             basePosition=list(map(float, center)), physicsClientId=cid))

def clear_boxes(self):
    for b in self._boxes:
        p.removeBody(b, physicsClientId=cid)
    self._boxes = []

def rays(self, origins, ends):
    # rayTestBatch accepts at most 16384 rays per call: chunk.
    origins = np.asarray(origins, dtype=np.float64); ends = np.asarray(ends, dtype=np.float64)
    frac = np.empty(len(origins), dtype=np.float64); obj = np.empty(len(origins), dtype=np.int64)
    for s in range(0, len(origins), 16384):
        res = p.rayTestBatch(origins[s:s + 16384].tolist(), ends[s:s + 16384].tolist(), physicsClientId=cid)
        for k, r in enumerate(res):
            obj[s + k] = r[0]; frac[s + k] = r[2]
    return frac, obj

def contact(self, pos, quat):
    self.set_body(pos, quat, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    p.performCollisionDetection(physicsClientId=cid)
    return bool(p.getContactPoints(bodyA=self.drone, physicsClientId=cid))

def closest_distance(self, pos, quat, max_dist=0.02):
    self.set_body(pos, quat, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    best = max_dist
    for b in [self.aviary.PLANE_ID] + self._boxes:      # every static body: the plane and the added boxes
        for c in p.getClosestPoints(bodyA=self.drone, bodyB=b, distance=max_dist, physicsClientId=cid):
            best = min(best, c[8])
    return float(best)

def close(self):
    self.aviary.close()
```

Replace every `cid` in the code above with `self.client`. Do not add any other method, member or behaviour.

## Acceptance (the reviewer checks; you cannot run it)
- `tests/test_gpusim_oracle.py` passes: 6 passed.
- `constants.py` has no import statement; `oracle.py` imports exactly the list above.
- Exactly two files added; nothing else in the tree changed.
