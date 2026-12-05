"""Physical and control constants for the gpusim CF2X replica."""
M = 0.027
J = (1.4e-05, 1.4e-05, 2.17e-05)
KF = 3.16e-10
KM = 7.94e-12
GRAVITY_ACC = 9.8
PHYS_DT = 1 / 240
PHYS_PER_CTRL = 4
CTRL_PER_NAV = 6
CTRL_DT = 1 / 60
# BaseAviary.__init__ value, pasted at full precision
MAX_RPM = 21702.64377525105
# getDynamicsInfo(drone, link)[3], links 0..3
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
# DSLPIDControl.__init__ (CF2X)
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
# M * g as DSLPIDControl uses it
GRAVITY = 0.2646
