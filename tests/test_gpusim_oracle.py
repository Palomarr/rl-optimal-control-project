import numpy as np
import pybullet as p
import pytest
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel

from dreamnav.gpusim import constants as C
from dreamnav.gpusim.oracle import BulletOracle


@pytest.fixture(scope="module")
def oracle():
    o = BulletOracle()
    yield o
    o.close()


def test_constants_match_live_aviary_and_pid(oracle):
    av, pid = oracle.aviary, oracle.pid
    assert C.M == av.M and tuple(np.diag(av.J)) == C.J and C.KF == av.KF and C.KM == av.KM
    assert C.MAX_RPM == pytest.approx(av.MAX_RPM, rel=1e-15) and C.GRAVITY_ACC == av.G
    for name in ["P_COEFF_FOR", "I_COEFF_FOR", "D_COEFF_FOR", "P_COEFF_TOR", "I_COEFF_TOR", "D_COEFF_TOR",
                 "MIXER_MATRIX"]:
        assert np.array_equal(np.asarray(getattr(C, name)), getattr(pid, name)), name
    for name in ["PWM2RPM_SCALE", "PWM2RPM_CONST", "MIN_PWM", "MAX_PWM", "GRAVITY"]:
        assert getattr(C, name) == getattr(pid, name), name


def test_prop_positions_match_urdf(oracle):
    assert C.PROP_POS == ((0.028, -0.028, 0.0), (-0.028, -0.028, 0.0), (-0.028, 0.028, 0.0), (0.028, 0.028, 0.0))
    drone = int(oracle.aviary.getDroneIds()[0])
    for link in range(4):
        info = p.getDynamicsInfo(drone, link, physicsClientId=oracle.client)
        assert np.allclose(info[3], C.PROP_POS[link], atol=1e-12)  # local inertial pos; getJointInfo[14] is all zeros


def test_gpusim_imports_without_pybullet():
    import subprocess
    import sys
    code = ("import sys; sys.modules['pybullet'] = None; sys.modules['gym_pybullet_drones'] = None\n"
            "import importlib, pkgutil, dreamnav.gpusim as g\n"
            "for m in pkgutil.iter_modules(g.__path__):\n"
            "    if m.name not in {'oracle', 'reference'}: importlib.import_module('dreamnav.gpusim.' + m.name)\n")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, check=False).returncode == 0
    bad = code + "import dreamnav.gpusim.oracle\n"  # known-bad: the oracle needs pybullet, so this must fail
    assert subprocess.run([sys.executable, "-c", bad], capture_output=True, check=False).returncode != 0


def test_physics_step_equals_aviary_step_from_hover():
    a = BulletOracle()
    a.set_body([0, 0, 1.5], [0, 0, 0, 1], [0.3, -0.2, 0.1], [0.5, 0.0, 2.0])
    rpm = np.array([14500.0, 14600.0, 14400.0, 14550.0])
    got = a.physics_step(rpm)
    b = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1, pyb_freq=240, ctrl_freq=240, gui=False,
                   initial_xyzs=np.array([[0, 0, 1.5]]))
    drone = int(b.getDroneIds()[0])
    p.resetBaseVelocity(drone, [0.3, -0.2, 0.1], [0.5, 0.0, 2.0], physicsClientId=b.getPyBulletClient())
    b.step(rpm[None])
    s = b._getDroneStateVector(0)
    assert np.array_equal(got["pos"], s[0:3]) and np.array_equal(got["quat"], s[3:7])
    assert np.array_equal(got["vel"], s[10:13]) and np.array_equal(got["ang_vel"], s[13:16])
    a.close(); b.close()


def test_pid_matches_fresh_dslpid_call(oracle):
    pid = DSLPIDControl(drone_model=DroneModel.CF2X)
    pid.reset()
    pid.last_rpy = np.array([0.01, -0.02, 3.1]); pid.integral_rpy_e = np.array([0.1, -0.2, 30.0])
    args = {"pos": np.array([0.1, 0.2, 1.0]), "quat": np.array(p.getQuaternionFromEuler([0.02, -0.01, 3.13])),
            "vel": np.array([0.2, 0.1, 0.0]), "ang_vel": np.zeros(3)}
    want = pid.computeControl(1 / 60, args["pos"], args["quat"], args["vel"], args["ang_vel"],
                              target_pos=args["pos"], target_vel=np.array([0.5, 0.0, 0.1]),
                              target_rpy=np.array([0, 0, -3.1]), target_rpy_rates=np.array([0, 0, 0.3]))[0]
    rpm, last, irpy, _ipos = oracle.pid(**args, last_rpy=np.array([0.01, -0.02, 3.1]),
                                      integral_rpy_e=np.array([0.1, -0.2, 30.0]), integral_pos_e=np.zeros(3),
                                      target_vel=np.array([0.5, 0.0, 0.1]), target_yaw=-3.1, target_yaw_rate=0.3)
    assert np.array_equal(rpm, want) and np.array_equal(irpy, pid.integral_rpy_e) and np.array_equal(last, pid.last_rpy)


def test_contact_and_rays_see_added_box(oracle):
    oracle.clear_boxes(); oracle.add_boxes([(np.array([1.0, 0, 1.5]), np.array([0.06, 1.0, 1.5]))])
    assert oracle.contact([1.0 - 0.06 - 0.06 + 0.001, 0, 1.5], [0, 0, 0, 1])
    assert not oracle.contact([0.0, 0, 1.5], [0, 0, 0, 1])
    oracle.set_body([-2.0, 0, 0.5], [0, 0, 0, 1], [0, 0, 0], [0, 0, 0])  # drone out of the ray's path
    frac, obj = oracle.rays(np.array([[0.0, 0, 1.5]]), np.array([[5.0, 0, 1.5]]))
    assert obj[0] >= 0 and frac[0] == pytest.approx((1.0 - 0.06) / 5.0, abs=1e-6)
    oracle.clear_boxes()
