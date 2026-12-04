# Phase 12r Part 1 results

## E2-fit

2026-12-04, `scripts/p12r/e2_fit.py --n 2000 --seed 0` (WSL, float64, PyBullet via `BulletOracle`). 2,000 states: pos in a 1 m cube at z = 1.5 m, tilt <= 60 deg, |v| <= 2 m/s, |w| <= 10 rad/s; RPM 90 % from [9440, 21666], 10 % from the rest of [0, MAX_RPM]. 24 distinct `Conventions` (vector/world dropped: same as vector/body). Strict E2 bound: 1e-9 m, 1e-8 m/s, 1e-7 rad/s, 1e-8 rad. Fallback: 1e-7 m, 1e-6 m/s, 1e-5 rad/s, 1e-7 rad.

| norm | frame | gyro | quat_update | position_uses | max dpos m | max dv m/s | max dw rad/s | max dq rad | bound |
|---|---|---|---|---|---|---|---|---|---|
| vector | body | True | bullet_expmap | new_vel | 9.13e-14 | 2.19e-11 | 4.06e-10 | 1.71e-12 | strict |
| vector | body | True | bullet_expmap | old_vel | 2.62e-04 | 2.19e-11 | 4.06e-10 | 1.71e-12 | - |
| vector | body | True | first_order | new_vel | 9.13e-14 | 2.19e-11 | 4.06e-10 | 8.53e-06 | - |
| vector | body | True | first_order | old_vel | 2.62e-04 | 2.19e-11 | 4.06e-10 | 8.53e-06 | - |
| component | world | True | first_order | new_vel | 6.91e-07 | 1.66e-04 | 4.16e-03 | 2.34e-05 | - |
| component | world | True | first_order | old_vel | 2.62e-04 | 1.66e-04 | 4.16e-03 | 2.34e-05 | - |
| component | body | True | first_order | new_vel | 1.13e-06 | 2.71e-04 | 6.47e-03 | 2.40e-05 | - |
| component | body | True | first_order | old_vel | 2.62e-04 | 2.71e-04 | 6.47e-03 | 2.40e-05 | - |
| component | world | True | bullet_expmap | new_vel | 6.91e-07 | 1.66e-04 | 4.16e-03 | 2.90e-05 | - |
| component | world | True | bullet_expmap | old_vel | 2.62e-04 | 1.66e-04 | 4.16e-03 | 2.90e-05 | - |
| component | body | True | bullet_expmap | new_vel | 1.13e-06 | 2.71e-04 | 6.47e-03 | 2.92e-05 | - |
| component | body | True | bullet_expmap | old_vel | 2.62e-04 | 2.71e-04 | 6.47e-03 | 2.92e-05 | - |
| vector | body | False | bullet_expmap | new_vel | 9.13e-14 | 2.19e-11 | 1.12e-01 | 4.75e-04 | - |
| vector | body | False | bullet_expmap | old_vel | 2.62e-04 | 2.19e-11 | 1.12e-01 | 4.75e-04 | - |
| vector | body | False | first_order | new_vel | 9.13e-14 | 2.19e-11 | 1.12e-01 | 4.75e-04 | - |
| vector | body | False | first_order | old_vel | 2.62e-04 | 2.19e-11 | 1.12e-01 | 4.75e-04 | - |
| component | body | False | first_order | new_vel | 1.13e-06 | 2.71e-04 | 1.14e-01 | 4.77e-04 | - |
| component | body | False | first_order | old_vel | 2.62e-04 | 2.71e-04 | 1.14e-01 | 4.77e-04 | - |
| component | body | False | bullet_expmap | new_vel | 1.13e-06 | 2.71e-04 | 1.14e-01 | 4.77e-04 | - |
| component | body | False | bullet_expmap | old_vel | 2.62e-04 | 2.71e-04 | 1.14e-01 | 4.77e-04 | - |
| component | world | False | first_order | new_vel | 6.91e-07 | 1.66e-04 | 1.13e-01 | 4.81e-04 | - |
| component | world | False | first_order | old_vel | 2.62e-04 | 1.66e-04 | 1.13e-01 | 4.81e-04 | - |
| component | world | False | bullet_expmap | new_vel | 6.91e-07 | 1.66e-04 | 1.13e-01 | 4.81e-04 | - |
| component | world | False | bullet_expmap | old_vel | 2.62e-04 | 1.66e-04 | 1.13e-01 | 4.81e-04 | - |

**Frozen (T4):** `Conventions()` = vector-norm damping, body frame, gyro on, Bullet exp-map quaternion update, position from the new velocity. It is the only variant inside the strict bound (worst |dv| 2.2e-11 m/s, |dw| 4.1e-10 rad/s: 450x and 250x under). The T3 defaults were already this variant, so only the comment changed. No missing convention; the Bullet source read and the stop rule were not needed.
