from types import SimpleNamespace

import numpy as np
import torch

from dreamnav.config import EnvConfig
from dreamnav.imagination import FlightReplay, imagined_return


def test_replay_wrap_preserves_environment_and_segment_boundaries():
    replay = FlightReplay(n_envs=2, capacity=4)
    for tick in range(4):
        obs = np.stack([np.full(44, 10 * stream + tick) for stream in range(2)])
        infos = [{"model_next_observation": x + 1, "collision": False, "sensor_validity": np.ones(32),
                  "goal_changed": tick == 2 and stream == 0} for stream, x in enumerate(obs)]
        replay.append(obs, np.zeros((2, 4)), infos, np.zeros(2, dtype=bool))

    batch = replay.sample(batch_size=32, length=2, device="cpu")
    first = batch["observations"][:, 0, 0]
    assert set(first.tolist()) == {2, 12}
    torch.testing.assert_close(batch["observations"][:, 1, 0], first + 1)
    torch.testing.assert_close(batch["next_observations"][:, 0, 0], first + 1)
    torch.testing.assert_close(batch["mask"][:, 0], torch.ones_like(first))
    torch.testing.assert_close(batch["mask"][:, 1], (first == 12).float())


def test_imagined_return_backpropagates_to_actor_through_frozen_dynamics():
    class World(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.motion_scale = torch.nn.Parameter(torch.tensor(.1), requires_grad=False)

        def step(self, obs, action, hidden):
            goal_x = obs[:, 41:42] - self.motion_scale * action[:, :1]
            prediction = torch.cat((obs[:, :41], goal_x, obs[:, 42:]), dim=-1)
            return prediction, obs.new_full((len(obs),), -20), hidden

    world = World()
    actor = torch.nn.Parameter(torch.zeros(4))
    policy = SimpleNamespace(get_distribution=lambda obs: SimpleNamespace(
        distribution=SimpleNamespace(mean=actor.expand(len(obs), -1))))
    normalizer = SimpleNamespace(obs_rms=SimpleNamespace(mean=np.zeros(44), var=np.ones(44)),
                                 epsilon=1e-8, clip_obs=10)
    obs = torch.zeros(2, 44)
    obs[:, :32] = 5
    obs[:, 41] = 2
    returns = imagined_return(world, policy, obs, None, torch.zeros(2, 4),
                              normalizer, EnvConfig(), horizon=5, positive_weight=torch.tensor(5.))
    returns.mean().backward()
    assert actor.grad[0] > 0
    torch.testing.assert_close(actor.grad[1:], torch.zeros(3))
    assert world.motion_scale.grad is None
