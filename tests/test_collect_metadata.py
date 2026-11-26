import json

import numpy as np
import pytest

from dreamnav.config import EnvConfig
from dreamnav.data import EpisodeWindows, collect, read_episodes
from dreamnav.layouts import challenge_layout

# Default max_steps on purpose: short episodes are all timeouts and let hard-coded counts pass.
CONFIGS = {"sparse": EnvConfig(), "challenge": EnvConfig(scenario="challenge")}


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    root = tmp_path_factory.mktemp("metadata")
    result = {}
    for name, config in CONFIGS.items():
        returned = collect(root / name, config, split="train", transitions=1500, seed=0)
        saved = json.loads((root / name / "train" / "manifest.json").read_text())
        result[name] = returned, saved, read_episodes(root / name / "train")
    return result


@pytest.mark.parametrize("name", list(CONFIGS))
def test_episode_metadata_keys_and_shapes(datasets, name):
    _, _, episodes = datasets[name]
    assert len(episodes) >= 3
    for ep in episodes:
        assert ep["pilot"].shape == () and ep["room"].shape == (3,) and ep["start"].shape == (3,)
        assert ep["room"].dtype == ep["start"].dtype == ep["gates"].dtype == np.float64
        k = len(ep["obstacle_centers"])
        assert ep["obstacle_centers"].shape == ep["obstacle_halves"].shape == (k, 3)
        assert ep["obstacle_centers"].dtype == ep["obstacle_halves"].dtype == np.float64
        assert ep["gates"].ndim == 2 and ep["gates"].shape[1] == 3
        assert np.allclose(ep["positions"][0], ep["start"], atol=.05)


def test_pilot_labels(datasets):
    assert {str(ep["pilot"]) for ep in datasets["sparse"][2]} == {"random", "guided"}
    assert {str(ep["pilot"]) for ep in datasets["challenge"][2]} == {"random", "astar"}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_manifest_counts_match_a_recount(datasets, name):
    returned, saved, episodes = datasets[name]
    assert returned == saved and saved["schema_version"] == 2
    assert saved["pilot"] == {"sparse": "guided-local", "challenge": "astar-privileged"}[name]
    collided = sum(bool(ep["collisions"][-1]) for ep in episodes)
    timed_out = sum(bool(ep["truncated"][-1]) for ep in episodes)
    assert saved["episodes"] == len(episodes) and saved["transitions"] == sum(len(ep["actions"]) for ep in episodes)
    assert saved["collision_episodes"] == collided and saved["timeout_episodes"] == timed_out
    assert saved["success_episodes"] == len(episodes) - collided - timed_out
    by_pilot = {}
    for ep in episodes:
        by_pilot[str(ep["pilot"])] = by_pilot.get(str(ep["pilot"]), 0) + len(ep["actions"])
    assert saved["transitions_by_pilot"] == by_pilot and sum(by_pilot.values()) == saved["transitions"]


def test_sparse_has_successes_and_no_gates(datasets):
    _, saved, episodes = datasets["sparse"]
    assert saved["success_episodes"] > 0
    for ep in episodes:
        assert np.array_equal(ep["room"], [4.0, 3.0, 3.0]) and ep["gates"].shape == (0, 3)
        assert np.allclose(ep["start"], [-3.35, 0, 1.2]) and len(ep["obstacle_centers"]) == 6


def test_challenge_metadata_matches_the_layout(datasets):
    for ep in datasets["challenge"][2]:
        layout = challenge_layout(int(ep["layout_id"]))
        assert np.array_equal(ep["room"], layout["room"]) and np.array_equal(ep["start"], layout["start"])
        assert np.array_equal(ep["gates"], layout["gates"]) and np.array_equal(ep["goals"], layout["goals"])
        assert np.array_equal(ep["obstacle_centers"], np.array([center for center, _ in layout["boxes"]]))
        assert np.array_equal(ep["obstacle_halves"], np.array([half for _, half in layout["boxes"]]))


@pytest.mark.parametrize("name", list(CONFIGS))
def test_windows_load_schema_2_episodes(datasets, name):
    window = EpisodeWindows(datasets[name][2])[0]
    assert window["observations"].shape == (32, 44) and window["mask"].sum() >= 1
