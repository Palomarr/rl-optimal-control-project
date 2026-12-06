import torch

from dreamnav.supermimic.normalization import EmpiricalNormalization


def test_norm_initial_forward():
    m = EmpiricalNormalization(2)
    x = torch.tensor([[1.0, -2.0]])
    assert torch.allclose(m(x), x / 1.01, atol=1e-7)


def test_norm_matches_literal_two_batches():
    m = EmpiricalNormalization(1)
    m.train()
    m.update(torch.tensor([[0.0], [2.0]]))
    assert m.count.dtype == torch.float64
    assert abs(m.count.item() - 2.0) < 1e-6
    assert abs(m.mean.item() - 1.0) < 1e-6
    assert abs(m.var.item() - 1.0) < 1e-6
    m.update(torch.tensor([[4.0], [4.0]]))
    assert abs(m.count.item() - 4.0) < 1e-6
    assert abs(m.mean.item() - 2.5) < 1e-6
    # 1 + 0.5 * (0 - 1 + 3 * (4 - 2.5)) = 2.75; the old mean in the variance line would give 5.0
    assert abs(m.var.item() - 2.75) < 1e-6


def test_norm_forward_does_not_update():
    m = EmpiricalNormalization(2)
    m.train()
    x = torch.tensor([[3.0, 4.0], [5.0, 6.0]])
    for _ in range(3):
        m(x)
    assert m.count.item() == 0
    assert torch.equal(m.mean, torch.zeros(2))
    assert torch.equal(m.var, torch.ones(2))


def test_norm_state_dict_roundtrip():
    m = EmpiricalNormalization(2)
    m.train()
    m.update(torch.tensor([[1.0, 2.0], [3.0, 8.0]]))
    sd = m.state_dict()
    assert set(sd) == {"mean", "var", "count"}
    n = EmpiricalNormalization(2)
    n.load_state_dict(sd)
    assert torch.equal(n.mean, m.mean)
    assert torch.equal(n.var, m.var)
    assert torch.equal(n.count, m.count)
    assert n.count.item() == 2
    assert torch.allclose(n.mean, torch.tensor([2.0, 5.0]), atol=1e-6)


def test_norm_grad_flows():
    m = EmpiricalNormalization(2)
    m.train()
    m.update(torch.tensor([[0.0, 0.0], [2.0, 6.0]]))  # var [1, 9]
    x = torch.tensor([[0.5, -1.5]], requires_grad=True)
    m(x).sum().backward()
    want = 1.0 / (torch.tensor([1.0, 3.0]) + 1e-2)
    assert torch.allclose(x.grad, want.unsqueeze(0), atol=1e-6)


def test_norm_update_is_noop_in_eval():
    m = EmpiricalNormalization(1)
    x = torch.tensor([[5.0], [7.0]])
    m.eval()
    m.update(x)
    assert m.count.item() == 0
    assert m.mean.item() == 0.0
    assert m.var.item() == 1.0
    m.train()
    m.update(x)
    assert m.count.item() == 2
    assert abs(m.mean.item() - 6.0) < 1e-6
