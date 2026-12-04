# Task: phase 12r T1 — `dreamnav/gpusim/rotations.py` batched torch rotation ports

Create exactly TWO new files: `dreamnav/gpusim/__init__.py` (empty file, 0 bytes) and `dreamnav/gpusim/rotations.py`.
Touch only those two. Do not create, edit or delete any other file (no scratch files, no patch files in the
project). Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`, `.claude/`. Do not run pytest (torch,
scipy and pybullet are not installed in your sandbox); do not install anything. Use LF line endings.
Imports in `rotations.py`: `math` and `torch` only (plus `__future__` if you want). No numpy. Module docstring
on line 1. No `print`.

The red test file is `tests/test_gpusim_rotations.py` (already in the tree; do not edit it). It must
pass (12 tests) after your change; the reviewer runs it.

**HOW TO WORK (a previous attempt ran out of output tokens while thinking and wrote nothing).**
Every formula you need is written out in full below; this is transcription, not derivation. Do NOT re-derive
or double-check the math in your head, and do not explore the repo (you need no other file).
1. Your FIRST tool call is `write` of `dreamnav/gpusim/__init__.py` (empty).
2. Your SECOND tool call is `write` of the complete `dreamnav/gpusim/rotations.py`, transcribing the references
   below directly into torch. Keep your thinking before this call under ~1000 tokens.
3. Then run `python3 -c "import ast,sys; ast.parse(open('dreamnav/gpusim/rotations.py').read())"` to check syntax,
   fix if needed, and stop. (torch is not installed, so do not try to import the module.)

## Interfaces (verbatim from the plan)
All functions are batched over the leading dims (`...`), are pure (no in-place writes to inputs), and return
the input dtype and device. Quaternions are xyzw (scalar last), as in PyBullet.

- `quat_to_matrix(q: Tensor[...,4]) -> Tensor[...,3,3]`: Bullet `getMatrixFromQuaternion`, xyzw, row-major.
- `bullet_euler_from_quat(q) -> Tensor[...,3]`: PyBullet's `getEulerFromQuaternion`. Explicit formula, **no
  asin clamp**. With q = (x, y, z, w) and `sarg = -2(x·z − w·y)`:
  - `sarg <= -0.99999` → `(0, -π/2, 2·atan2(x, -y))`;
  - `sarg >= 0.99999` → `(0, π/2, 2·atan2(-x, y))`;
  - otherwise `(atan2(2(y·z + w·x), w²−x²−y²+z²), asin(sarg), atan2(2(x·y + w·z), w²+x²−y²−z²))`.
  Output order is (roll, pitch, yaw) = index 0, 1, 2. Compute all three branches and select with
  `torch.where`. In the non-gimbal branch, evaluate `asin` on `sarg.clamp(-1, 1)` ONLY inside the where
  operand so NaN cannot appear in unselected lanes; selected lanes there have |sarg| < 0.99999 so the clamp
  never changes them.
- `scipy_euler_xyz_from_matrix(R: Tensor[...,3,3]) -> Tensor[...,3]`: equals scipy 1.18.1
  `Rotation.from_matrix(R).as_euler('XYZ')` (intrinsic XYZ), including the gimbal branch. Two steps, both
  given in full below: (1) matrix → quaternion (`_from_matrix_orthogonal`), (2) quaternion → angles
  (`as_euler` + `_get_angles`).
- `scipy_quat_from_euler_xyz(e: Tensor[...,3]) -> Tensor[...,4]`: equals `Rotation.from_euler('XYZ', e).as_quat()`
  (xyzw). scipy's `as_quat()` default is `canonical=False`, so NO sign flip: return the composed quaternion as is.
- `quat_mul(a, b) -> Tensor[...,4]`: Hamilton product a⊗b in xyzw (same as scipy `compose_quat(a, b)` below),
  so that `quat_to_matrix(quat_mul(a, b)) == quat_to_matrix(a) @ quat_to_matrix(b)`.
- `quat_normalize(q) -> Tensor[...,4]`: `q / q.norm(dim=-1, keepdim=True)`.
- `rotate(q, v: Tensor[...,3]) -> Tensor[...,3]`: world = R(q)·v, i.e. `(quat_to_matrix(q) @ v[..., None])[..., 0]`
  (any algebraically equal form is fine; the test tolerance is 1e-13).

## Reference: Bullet `btMatrix3x3::setRotation` (port for `quat_to_matrix`)
```
d = x*x + y*y + z*z + w*w;  s = 2 / d
xs = x*s; ys = y*s; zs = z*s
wx = w*xs; wy = w*ys; wz = w*zs
xx = x*xs; xy = x*ys; xz = x*zs
yy = y*ys; yz = y*zs; zz = z*zs
R = [[1 - (yy + zz), xy - wz,       xz + wy      ],
     [xy + wz,       1 - (xx + zz), yz - wx      ],
     [xz - wy,       yz + wx,       1 - (xx + yy)]]
```
Build it with `torch.stack` (rows stacked on dim -2), not by writing into a preallocated tensor.

## Reference: scipy 1.18.1 `_from_matrix_orthogonal` (matrix → quat, xyzw)
```
trace = R[...,0,0] + R[...,1,1] + R[...,2,2]
decision = stack([R00, R11, R22, trace], -1);  choice = argmax(decision, -1)   # first max wins on ties (torch.argmax and numpy agree)
case 0: [1 - trace + 2*R00, R10 + R01,          R20 + R02,          R21 - R12]
case 1: [R10 + R01,         1 - trace + 2*R11,  R21 + R12,          R02 - R20]
case 2: [R20 + R02,         R21 + R12,          1 - trace + 2*R22,  R10 - R01]
case 3: [R21 - R12,         R02 - R20,          R10 - R01,          1 + trace]
quat = the case selected by choice (use torch.where per case, or gather);  quat = quat / norm(quat, -1)
```
(Rij means `R[..., i, j]`.)

## Reference: scipy 1.18.1 `as_euler(quat, 'XYZ')` with `_get_angles`, already specialised to 'XYZ'
For intrinsic 'XYZ', scipy reverses the axes to i=2, j=1, k=0; symmetric=False; sign=-1; extrinsic=False;
lamb=π/2. With quat = (x, y, z, w):
```
a = w - y
b = z - x
c = y + w
d = -x - z
eps = 1e-7
half_sum  = atan2(b, a)
half_diff = atan2(d, c)
angles = zeros(..., 3)
angles[1] = 2 * atan2(hypot(c, d), hypot(a, b))
angle_first = 2; angle_third = 0          # because extrinsic is False
case1 = |angles[1]| <= eps
case2 = |angles[1] - π| <= eps
case0 = ~(case1 | case2)
angles[0] = where(case1, 2*half_sum, 2*half_diff * 1)            # (-1 only if extrinsic; here +1)
angles[2] = where(case0, half_sum - half_diff, angles[2])        # angles[2] is still 0 here
a3 = where(case0, half_sum + half_diff, angles[0])               # angles[angle_third] = angles[0] as just set
a3 = a3 * sign            # sign = -1 (not symmetric)
angles[1] = angles[1] - lamb   # lamb = π/2
angles[0] = a3
angles = (angles + π) % (2π) - π      # torch.remainder matches Python/numpy % for floats
```
Be careful with the ORDER above: `angles[0]` is first set to the gimbal value, then `a3` reads that value for
the non-case0 lanes, then multiplies by sign, then is written back to `angles[0]`. Build the result with
`torch.stack` of the three final components; do not mutate in place. Use `torch.hypot`, `torch.atan2`,
`math.pi`.

## Reference: scipy 1.18.1 `from_euler('XYZ', e)` (for `scipy_quat_from_euler_xyz`)
```
make_elementary(axis, angle): quat = zeros(...,4); quat[3] = cos(angle/2); quat[axis] = sin(angle/2)
q = make_elementary(0, e[...,0])
q = compose_quat(q, make_elementary(1, e[...,1]))     # intrinsic: compose(q, axis_quat)
q = compose_quat(q, make_elementary(2, e[...,2]))
compose_quat(p, q):
    cross = cross(p[...,:3], q[...,:3])
    qx = p3*q0 + q3*p0 + cross0
    qy = p3*q1 + q3*p1 + cross1
    qz = p3*q2 + q3*p2 + cross2
    qw = p3*q3 - p0*q0 - p1*q1 - p2*q2
    return stack([qx, qy, qz, qw], -1)
```
No normalisation and no sign canonicalisation afterwards. `quat_mul(a, b)` must be exactly `compose_quat(a, b)`.

## Acceptance
- `dreamnav/gpusim/__init__.py` exists and is empty.
- `rotations.py` defines exactly the seven public functions above with those names; private helpers start with `_`.
- Every function returns the input dtype: no `torch.tensor(...)` constants without `dtype=x.dtype, device=x.device`;
  prefer Python floats (`math.pi`) in arithmetic, `torch.zeros_like` / `torch.full_like` for constant tensors.
- `ruff check dreamnav/gpusim/rotations.py` is clean (project config in pyproject.toml; imports sorted; no unused names).
- Report the final content of `dreamnav/gpusim/rotations.py` in your summary.
