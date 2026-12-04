"""T2 probe: print the live CF2X aviary and DSLPID constants with full precision (Claude-only helper)."""
import contextlib
import inspect
import io

import numpy as np
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.envs.BaseAviary import BaseAviary
from gym_pybullet_drones.utils.enums import DroneModel

np.set_printoptions(precision=17, floatmode="unique")
with contextlib.redirect_stdout(io.StringIO()):
    av = CtrlAviary(DroneModel.CF2X, num_drones=1, pyb_freq=240, ctrl_freq=60, gui=False)
    pid = DSLPIDControl(DroneModel.CF2X)
for n in ["M", "KF", "KM", "G", "MAX_RPM", "GRAVITY", "HOVER_RPM", "PYB_FREQ", "CTRL_FREQ"]:
    print(n, repr(getattr(av, n, None)))
print("J", repr(np.diag(av.J).tolist()))
for n in ["P_COEFF_FOR", "I_COEFF_FOR", "D_COEFF_FOR", "P_COEFF_TOR", "I_COEFF_TOR", "D_COEFF_TOR",
          "MIXER_MATRIX"]:
    v = getattr(pid, n)
    print(n, v.dtype, repr(v.tolist()))
for n in ["PWM2RPM_SCALE", "PWM2RPM_CONST", "MIN_PWM", "MAX_PWM", "GRAVITY"]:
    v = getattr(pid, n)
    print(n, type(v).__name__, repr(v))
src = inspect.getsource(BaseAviary.__init__)
print([l.strip() for l in src.splitlines() if "MAX_RPM" in l or "self.GRAVITY" in l])
src = inspect.getsource(DSLPIDControl.__init__)
print([l.strip() for l in src.splitlines() if "GRAVITY" in l])
av.close()
