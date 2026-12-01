import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamnav.calibrate import one_step_logits
from dreamnav.data import segments
from dreamnav.model import GRUWorldModel, TransformerWorldModel
from dreamnav.train import batch_loss

_spec = importlib.util.spec_from_file_location("reference_transformer",
                                               Path(__file__).parent / "reference_transformer.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

TINY = dict(d_model=16, layers=2, heads=2, feedforward=32, context=8)
TOL = dict(atol=1e-5, rtol=1e-5)


def make(seed=0, **config):
    torch.manual_seed(seed)
    model = TransformerWorldModel(mean=np.linspace(-.5, .5, 44), std=np.linspace(.5, 2., 44), lead_steps=5,
                                  **(TINY | config))           # default mean 0 / std 1 would hide missing normalisation
    with torch.no_grad():
        model.delta.weight.normal_(std=.3)          # untrained deltas are ~0 and would hide wrong features
        model.collision.weight.mul_(8)
        model.lead.weight.mul_(8)
    return model.eval()


def inputs(batch, length, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(batch, length, 44, generator=generator),
            torch.rand(batch, length, 4, generator=generator) * 2 - 1)


def window(t, context=8):
    return slice(max(0, t + 1 - context), t + 1)


def count(model):
    return sum(p.numel() for p in model.parameters())


def close(got, want):
    assert got.shape == want.shape
    assert torch.allclose(got, want, **TOL), float((got - want).abs().max())


def test_parameter_counts():
    assert count(TransformerWorldModel(lead_steps=5)) == 90_542
    assert count(TransformerWorldModel()) == 90_542 - 65
    assert count(TransformerWorldModel(lead_steps=5, d_model=128, layers=3, heads=4, feedforward=256,
                                       context=32)) == 430_574
    assert count(GRUWorldModel(lead_steps=5)) == 95_982


def test_configuration_heads_and_refusals():
    torch.manual_seed(0)
    model = TransformerWorldModel(lead_steps=5)
    assert model.model_config == dict(d_model=64, layers=2, heads=4, feedforward=128, context=32)
    assert model.context == 32 and model.lead_steps == 5 and len(model.blocks) == 2
    assert float(model.delta.bias.abs().max()) == 0 and .0005 < float(model.delta.weight.std()) < .002
    assert bool((model.collision.bias == -3).all()) and bool((model.lead.bias == -3).all())
    plain = TransformerWorldModel()
    assert plain.lead_steps is None and not hasattr(plain, "lead")
    obs, act = inputs(1, 2)
    with pytest.raises(ValueError, match="no lead head"):
        plain(obs, act, return_lead=True)
    with pytest.raises(ValueError):
        TransformerWorldModel(d_model=30, heads=4)
    with pytest.raises(ValueError):
        TransformerWorldModel(context=1)
    assert set(model.state_dict()) >= {"mean", "std", "position.weight", "token_proj.weight", "norm.weight",
                                       "blocks.0.query.weight", "blocks.1.ff2.bias"}


def test_single_pass_forward_matches_the_reference_at_every_position():
    model = make()
    obs, act = inputs(3, 8)
    prediction, collision, hidden, lead = model(obs, act, return_lead=True)
    assert prediction.shape == (3, 8, 44) and collision.shape == (3, 8) and lead.shape == (3, 8)
    for t in range(8):
        want = ref.reference_outputs(model, obs[:, :t + 1], act[:, :t + 1])
        close(prediction[:, t], want[0])
        close(collision[:, t], want[1])
        close(lead[:, t], want[2])
    three = model(obs, act)
    assert len(three) == 3 and torch.equal(three[0], prediction) and torch.equal(three[1], collision)


def test_the_step_loop_slides_the_window():
    model = make()
    obs, act = inputs(2, 16)
    hidden = None
    for t in range(16):
        prediction, collision, hidden, lead = model.step(obs[:, t], act[:, t], hidden, return_lead=True)
        assert prediction.shape == (2, 44) and collision.shape == (2,) and lead.shape == (2,)
        want = ref.reference_outputs(model, obs[:, window(t)], act[:, window(t)])
        close(prediction, want[0])
        close(collision, want[1])
        close(lead, want[2])
    assert len(model.step(obs[:, 0], act[:, 0])) == 3


@pytest.mark.parametrize("chunks", [(16,), (5, 11), (8, 1, 7), (3, 3, 10), (8, 8)])
def test_forward_in_chunks_matches_the_reference(chunks):
    model = make()
    obs, act = inputs(2, 16)
    hidden, start, predictions, collisions, leads = None, 0, [], [], []
    for size in chunks:
        p, c, hidden, l = model(obs[:, start:start + size], act[:, start:start + size], hidden, return_lead=True)
        assert p.shape == (2, size, 44) and c.shape == (2, size) and l.shape == (2, size)
        predictions.append(p), collisions.append(c), leads.append(l)
        start += size
    predictions, collisions, leads = torch.cat(predictions, 1), torch.cat(collisions, 1), torch.cat(leads, 1)
    for t in range(16):
        want = ref.reference_outputs(model, obs[:, window(t)], act[:, window(t)])
        close(predictions[:, t], want[0])
        close(collisions[:, t], want[1])
        close(leads[:, t], want[2])


@pytest.mark.parametrize("history", [0, 3, 5, 12])
def test_a_rollout_after_expand_hidden_matches_the_reference(history):
    model = make()
    n, steps, keep = 4, 3, 5                                   # keep = context - steps
    obs, act = inputs(1, 12)
    hidden = None
    for t in range(history):
        _, _, hidden = model.step(obs[:, t], act[:, t], hidden)
    kept = slice(max(0, history - keep), history)
    starts, plans = inputs(n, steps, seed=2)
    state = model.expand_hidden(hidden, n, steps)
    assert (state is None) == (history == 0)
    current, fed = starts[:, 0], []
    for j in range(steps):
        fed.append(current)
        current, collision, state, lead = model.step(current, plans[:, j], state, return_lead=True)
        window_obs = torch.cat([obs[:, kept].expand(n, -1, -1), torch.stack(fed, 1)], 1)
        window_act = torch.cat([act[:, kept].expand(n, -1, -1), plans[:, :j + 1]], 1)
        want = ref.reference_outputs(model, window_obs, window_act)
        close(current, want[0])
        close(collision, want[1])
        close(lead, want[2])


def test_expand_hidden_edges():
    model = make()
    obs, act = inputs(1, 3)
    hidden = None
    for t in range(3):
        _, _, hidden = model.step(obs[:, t], act[:, t], hidden)
    assert model.expand_hidden(None, 4, 3) is None
    for steps in (8, 9):
        with pytest.raises(ValueError, match="steps"):
            model.expand_hidden(hidden, 4, steps)
        with pytest.raises(ValueError, match="steps"):
            model.expand_hidden(None, 4, steps)
    assert model.expand_hidden(hidden, 4, 7) is not None       # context - 1 is the largest allowed


def test_gru_expand_hidden():
    obs, act = inputs(1, 3)
    gru = GRUWorldModel()
    _, _, gru_hidden = gru.step(obs[:, 0], act[:, 0])
    expanded = gru.expand_hidden(gru_hidden, 4, 3)
    assert expanded.shape == (1, 4, 128) and expanded.is_contiguous()
    assert torch.equal(expanded, gru_hidden.expand(-1, 4, -1))
    assert gru.expand_hidden(None, 4, 3) is None
    assert gru.expand_hidden(gru_hidden, 4, 999).shape == (1, 4, 128)   # steps is ignored by the GRU


@pytest.mark.parametrize("history", [5, 10])                   # a part-filled and a full window
def test_step_and_expand_hidden_leave_their_input_alone(history):
    model = make()
    obs, act = inputs(1, 12)
    probe_obs, probe_act = inputs(1, 2, seed=3)
    starts, plans = inputs(4, 3, seed=2)

    def replay():
        state = None
        for t in range(history):
            _, _, state = model.step(obs[:, t], act[:, t], state)
        return state

    hidden = replay()
    before = model.step(probe_obs[:, 0], probe_act[:, 0], hidden)[0]
    rollouts = []
    for _ in range(2):
        state, current, out = model.expand_hidden(hidden, 4, 3), starts[:, 0], []
        for j in range(3):
            current, _, state = model.step(current, plans[:, j], state)
            out.append(current)
        rollouts.append(torch.stack(out))
    assert torch.equal(rollouts[0], rollouts[1])
    model.step(probe_obs[:, 1], probe_act[:, 1], hidden)        # result thrown away on purpose
    after = model.step(probe_obs[:, 0], probe_act[:, 0], hidden)[0]
    assert torch.equal(before, after)
    assert torch.equal(model.step(probe_obs[:, 0], probe_act[:, 0], replay())[0], after)


def test_the_training_rollout_gradient_flows_through_the_cache():
    model = make().train()
    obs, act = inputs(3, 8, seed=4)
    burn, steps = 5, 3
    weight = model.encoder[0].weight
    _, _, hidden = model(obs[:, :burn], act[:, :burn])
    current, total = obs[:, burn], 0
    for k in range(steps):
        current, _, hidden = model.step(current, act[:, burn + k], hidden)
        total = total + current.square().sum()
    got = torch.autograd.grad(total, weight)[0]
    fed, total = [obs[:, burn]], 0
    for k in range(steps):
        window_obs = torch.cat([obs[:, :burn], torch.stack(fed, 1)], 1)
        following = ref.reference_outputs(model, window_obs, act[:, :burn + k + 1])[0]
        total = total + following.square().sum()
        fed.append(following)
    want = torch.autograd.grad(total, weight)[0]
    assert float(want.abs().sum()) > 0
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), float((got - want).abs().max())


def test_batch_loss_runs_and_reaches_every_parameter():
    model = make().train()
    obs, act = inputs(3, 8, seed=5)
    batch = {"observations": obs, "actions": act, "next_observations": inputs(3, 8, seed=6)[0],
             "mask": torch.ones(3, 8), "sensor_validity": torch.ones(3, 8, 32),
             "collisions": torch.zeros(3, 8), "lead": torch.zeros(3, 8)}
    loss, base, lead = batch_loss(model, batch, torch.tensor(2.), rollout_steps=3,
                                  lead_weight=torch.tensor(2.), return_parts=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())


def test_calibration_logits_match_a_step_loop():
    model = make()
    rng = np.random.default_rng(0)
    goal_changed = np.zeros(150, dtype=bool)
    goal_changed[60] = True
    ended = np.zeros(150, dtype=bool)
    ended[-1] = True
    episode = {"observations": rng.normal(size=(150, 44)).astype(np.float32),
               "actions": rng.uniform(-1, 1, (150, 4)).astype(np.float32),
               "collisions": np.zeros(150, dtype=bool), "goal_changed": goal_changed,
               "terminated": ended, "truncated": np.zeros(150, dtype=bool)}
    logits, labels = one_step_logits(model, [episode])
    expected = []
    with torch.inference_mode():
        for begin, end in segments(episode):
            hidden = None
            for t in range(begin, end):
                _, logit, hidden = model.step(torch.tensor(episode["observations"][t:t + 1]),
                                              torch.tensor(episode["actions"][t:t + 1]), hidden)
                expected.append(logit)
    assert logits.shape == (150,) and len(labels) == 150
    close(logits, torch.cat(expected))


def test_only_the_new_position_is_computed_until_the_window_slides():
    model = make()
    obs, act = inputs(2, 12)
    rows = []
    model.blocks[-1].ff1.register_forward_hook(lambda module, args, output: rows.append(args[0].numel() // 16))
    hidden = None
    for t in range(12):
        _, _, hidden = model.step(obs[:, t], act[:, t], hidden)
    assert rows == [2] * 8 + [2 * 8] * 4
    rows.clear()
    model(obs[:, :8], act[:, :8])
    assert rows == [2 * 8]                                      # the training path is one pass


def test_expand_hidden_recomputes_once_then_rollouts_use_the_cache():
    model = make()
    obs, act = inputs(2, 12)
    rows = []
    model.blocks[-1].ff1.register_forward_hook(lambda module, args, output: rows.append(args[0].numel() // 16))
    one = model.step(obs[:1, 0], act[:1, 0])[2]
    for t in range(1, 7):
        one = model.step(obs[:1, t], act[:1, t], one)[2]
    rows.clear()
    state = model.expand_hidden(one, 4, 3)                      # 7 tokens -> keep 5: one recompute at batch 1
    starts, plans = inputs(4, 3, seed=2)
    for j in range(3):
        _, _, state = model.step(starts[:, j], plans[:, j], state)
    assert rows == [5] + [4] * 3


def test_a_batched_rollout_equals_independent_rollouts():
    model = make()
    obs, act = inputs(1, 12)
    hidden = None
    for t in range(10):
        _, _, hidden = model.step(obs[:, t], act[:, t], hidden)
    starts, plans = inputs(4, 3, seed=2)

    def rollout(first, actions):
        state, current, out = model.expand_hidden(hidden, len(first), 3), first, []
        for j in range(3):
            current, _, state = model.step(current, actions[:, j], state)
            out.append(current)
        return torch.stack(out, 1)

    together = rollout(starts[:, 0], plans)
    for i in range(4):
        close(together[i:i + 1], rollout(starts[i:i + 1, 0], plans[i:i + 1]))


def replayed(model, obs, act, history):
    hidden = None
    for t in range(history):
        _, _, hidden = model.step(obs[:, t], act[:, t], hidden)
    return hidden


def test_an_older_rollout_state_survives_a_branch():
    model = make()
    obs, act = inputs(1, 12)
    hidden = replayed(model, obs, act, 10)
    starts, plans = inputs(4, 3, seed=2)
    _, other = inputs(4, 3, seed=5)

    def rollout(actions):
        state, current, out = model.expand_hidden(hidden, 4, 3), starts[:, 0], []
        for j in range(3):
            current, _, state = model.step(current, actions[:, j], state)
            out.append(current)
        return out

    straight = rollout(plans)
    branched = rollout(torch.stack([plans[:, 0], other[:, 1], other[:, 2]], 1))
    first, _, state1 = model.step(starts[:, 0], plans[:, 0], model.expand_hidden(hidden, 4, 3))
    second, _, state2 = model.step(first, plans[:, 1], state1)
    side, _, side_state = model.step(first, other[:, 1], state1)          # a second step from the same state
    close(side, branched[1])
    close(model.step(second, plans[:, 2], state2)[0], straight[2])        # the first branch is untouched
    close(model.step(side, other[:, 2], side_state)[0], branched[2])
    assert torch.equal(model.step(first, plans[:, 1], state1)[0], second)


def test_a_rollout_state_can_run_past_its_steps_and_be_expanded_again():
    model = make()
    obs, act = inputs(1, 12)
    hidden = replayed(model, obs, act, 3)
    starts, plans = inputs(4, 9, seed=2)
    state, current, fed = model.expand_hidden(hidden, 4, 2), starts[:, 0], []
    for j in range(9):                                          # 3 + 9 tokens: past the 2 steps, then past the context
        fed.append(current)
        current, collision, state, lead = model.step(current, plans[:, j], state, return_lead=True)
        window_obs = torch.cat([obs[:, :3].expand(4, -1, -1), torch.stack(fed, 1)], 1)[:, -8:]
        window_act = torch.cat([act[:, :3].expand(4, -1, -1), plans[:, :j + 1]], 1)[:, -8:]
        want = ref.reference_outputs(model, window_obs, window_act)
        close(current, want[0])
        close(collision, want[1])
        close(lead, want[2])
    one = model.expand_hidden(hidden, 1, 4)
    for j in range(2):
        _, _, one = model.step(obs[:, 3 + j], act[:, 3 + j], one)
    again = model.expand_hidden(one, 4, 2)                      # 5 tokens, keep 6: nothing is trimmed
    got = model.step(starts[:, 0], plans[:, 0], again)
    window_obs = torch.cat([obs[:, :5].expand(4, -1, -1), starts[:, :1]], 1)
    window_act = torch.cat([act[:, :5].expand(4, -1, -1), plans[:, :1]], 1)
    want = ref.reference_outputs(model, window_obs, window_act)
    close(got[0], want[0])
    close(got[1], want[1])
