"""A13: conservative pair culling + per-pair stopping in geometry.clearance must not change results."""
import math

import pytest
import torch

from dreamnav.gpusim import constants as C
from dreamnav.gpusim import geometry
from dreamnav.gpusim.layout_pool import build_pool
from dreamnav.gpusim.sim import GpuSim


def t64(x):
    return torch.as_tensor(x, dtype=torch.float64)


def _two_box_case():
    """Upright drone at the origin: box B beside it (centre distance 0.10, true gap 0.10 - R = 0.04) and
    box A above it (centre distance 0.08, true gap 0.08 - L = 0.0675). B is the nearest pair but has the
    larger centre distance, so culling without the cylinder's bounding radius would wrongly drop it."""
    pos = t64([[0.0, 0.0, 1.0]])
    quat = t64([[0.0, 0.0, 0.0, 1.0]])
    bc = t64([[[0.10 + 0.2, 0.0, 1.0], [0.0, 0.0, 1.0 + 0.08 + 0.2]]])
    bh = t64([[[0.2, 0.2, 0.2], [0.2, 0.2, 0.2]]])
    bm = torch.tensor([[True, True]])
    return pos, quat, bc, bh, bm


def test_nearest_pair_with_larger_centre_distance_is_kept():
    got = float(geometry.clearance(*_two_box_case())[0])
    assert abs(got - (0.10 - C.CYL_RADIUS)) < 1e-9


def test_known_bad_cull_without_bounding_radius_changes_result(monkeypatch):
    monkeypatch.setattr(geometry, "CULL_RADIUS", 0.0)
    monkeypatch.setattr(geometry, "CULL_MARGIN", 0.0)
    got = float(geometry.clearance(*_two_box_case())[0])
    assert abs(got - (0.10 - C.CYL_RADIUS)) > 1e-3  # the guard is real: a wrong bound is visible here


def test_cull_matches_no_cull_on_random_poses(monkeypatch):
    pool = build_pool(range(600000, 600032))
    g = torch.Generator().manual_seed(5)
    n = 3000
    li = torch.randint(0, len(pool.ids), (n,), generator=g)
    W = pool.W.double()[li]
    u = torch.rand(n, 3, generator=g, dtype=torch.float64)
    pos = torch.stack([8 * u[:, 0] - 4, (2 * u[:, 1] - 1) * W, 3 * u[:, 2]], dim=-1)
    q = torch.randn(n, 4, generator=g, dtype=torch.float64)
    q = q / q.norm(dim=-1, keepdim=True)
    args = (pos, q, pool.box_c.double()[li], pool.box_h.double()[li], pool.box_mask[li])
    culled = geometry.clearance(*args, shrink=geometry.CONTACT_SHRINK)
    monkeypatch.setattr(geometry, "CULL_MARGIN", math.inf)
    full = geometry.clearance(*args, shrink=geometry.CONTACT_SHRINK)
    assert (culled - full).abs().max() <= 1e-9


def _fast_approach(steps=6):
    pool = build_pool(range(600000, 600016))
    n = 16
    sim = GpuSim(pool, n_envs=n, device="cpu", dtype=torch.float64, seed=0)
    sim.reset(torch.arange(n))
    li = sim.layout_index
    # first masked obstacle box (index >= 6; 0-5 are the room walls) of each layout
    obst = pool.box_mask[li].clone()
    obst[:, :6] = False
    j = obst.long().argmax(dim=1)
    c = pool.box_c.double()[li, j]
    h = pool.box_h.double()[li, j]
    pos = c.clone()
    pos[:, 0] = c[:, 0] - h[:, 0] - C.CYL_RADIUS - 0.05  # 5 cm from the box's -x face
    pos[:, 2] = c[:, 2].clamp(0.4, 2.6)
    vel = torch.zeros(n, 3, dtype=torch.float64)
    vel[:, 0] = sim.config.max_speed_xy  # already at full speed toward the box
    quat = torch.zeros(n, 4, dtype=torch.float64)
    quat[:, 3] = 1.0
    sim.rigid = type(sim.rigid)(pos, quat, vel, torch.zeros(n, 3, dtype=torch.float64))
    sim.force_quat = quat.clone()
    act = torch.zeros(n, 4)
    act[:, 0] = 1.0
    cl, it = [], []
    for _ in range(steps):
        _, _, _, _, _, info = sim.step(act)
        cl.append(info["contact_clearance"])
        it.append(info["collision_iter"])
    return torch.stack(cl), torch.stack(it), obst.any(dim=1)


def test_fast_approach_same_with_and_without_culling(monkeypatch):
    cl_a, it_a, has = _fast_approach()
    monkeypatch.setattr(geometry, "CULL_MARGIN", math.inf)
    cl_b, it_b, _ = _fast_approach()
    assert has.all()
    assert int((it_a >= 0).any(dim=0)[has].sum()) >= int(has.sum()) // 2  # the approach really collides
    assert torch.equal(it_a, it_b)
    assert (cl_a - cl_b).abs().max() <= 1e-9



# A14: golden poses (scripts/p12r/diag/clearance_golden.py, seed 13) that penetrate one box by 0.7-3.2 cm; on CUDA
# fp32 their projection ended 7e-9..2.4e-7 apart, above the old `dist <= 1e-9` cutoff, so they reported ~0 instead
# of -depth. (pos, quat xyzw, box centre, box half extents)
PENETRATING = (
    ([-1.9748201647296417, 0.8313099923148674, 0.46905860289627266], [0.22038665164781604, -0.6516923894214683, 0.71434756519916, -0.1281963706180222],
     [-1.573888981804099, 1.0364287100349843, 1.0896622591764247], [0.37473972735498007, 0.44530166923212555, 1.0896622591764247]),
    ([0.1378287539468026, 0.4155465105108833, 0.9502895713201153], [-0.45773527104021045, -0.7105293375479037, -0.10115747372821796, -0.5247796181621455],
     [-0.08233544164330686, 0.8175966852901262, 0.7089116130486739], [0.19700980898851816, 0.49849497325911823, 0.7089116130486739]),
    ([-0.2982462747231436, -0.9015803428506184, 0.9236902825274755], [0.09736684198849599, -0.1538262266572246, 0.058194140697936464, 0.9815653987697488],
     [-0.7025988013550997, -0.45592880187153484, 0.7789942148263448], [0.37263161682608964, 0.41221636540537904, 0.7789942148263448]),
    ([-0.3578910649254077, -0.5626452998255603, 2.9111937737695253], [0.08254430671857635, 0.19631252498015891, 0.6977234403244161, -0.6839808701901865],
     [0.0, 0.0, 3.0], [4.0, 2.199589725211296, 0.06]),
    ([-0.44684538075471725, 0.770872289082456, 2.085069710486991], [0.09458743247015668, 0.08545157174021249, -0.00814323510023233, 0.9918089202199852],
     [-0.025000000000000022, 0.5922512898935682, 1.5], [0.38004562013675397, 0.3071946840017489, 1.5]),
    ([3.1681371843207504, -1.9256046283828396, 2.408701711099189], [-0.3629278010739046, -0.005107484804740383, 0.2235184099154923, -0.9045976150949545],
     [0.0, -2.008088309245399, 1.5], [4.0, 0.06, 1.5]),
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA"))])
@pytest.mark.parametrize("shrink", [0.0, geometry.CONTACT_SHRINK])
def test_fp32_penetration_reports_negative_depth_like_fp64(device, shrink):
    args = [t64([[r[k] for r in PENETRATING]]).squeeze(0) for k in range(2)]
    args += [t64([[r[k]] for r in PENETRATING]) for k in (2, 3)]
    args.append(torch.ones(len(PENETRATING), 1, dtype=torch.bool))
    args = [a.to(device) for a in args]
    ref = geometry.clearance(*args, shrink=shrink)
    got = geometry.clearance(*(a.float() if a.is_floating_point() else a for a in args), shrink=shrink).double()
    assert bool((ref < -0.005).all())
    assert float((got - ref).abs().max()) < 1e-5
