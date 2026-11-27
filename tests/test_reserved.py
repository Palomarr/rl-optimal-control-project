import json

import pytest

from dreamnav.config import EnvConfig, check_not_reserved
from dreamnav.data import collect
from dreamnav.env import DreamNavEnv


def test_reserved_block_is_half_open():
    for layout_id in (0, 1_999_999, 2_000_000, 2_499_999):
        check_not_reserved(layout_id)
    for layout_id in (2_500_000, 2_500_099, 2_600_000, 2_999_999):
        with pytest.raises(ValueError, match="reserved"):
            check_not_reserved(layout_id)


def test_collect_refuses_reserved_layouts(tmp_path):
    with pytest.raises(ValueError, match="reserved"):
        collect(tmp_path, EnvConfig(max_steps=5), "test", transitions=5, seed=500_000)
    assert not list((tmp_path / "test").glob("episode-*.npz"))


def test_collect_stops_at_the_reserved_block(tmp_path):
    with pytest.raises(ValueError, match="reserved"):
        collect(tmp_path, EnvConfig(max_steps=5), "test", transitions=1000, seed=499_998)
    assert len(list((tmp_path / "test").glob("episode-*.npz"))) == 2
    saved = json.loads((tmp_path / "test/manifest.json").read_text())
    assert [saved["eval_only"], saved["complete"], saved["episodes"]] == [True, False, 2]   # test split, no flag
    assert saved["mix"]["layout_ranges"] == [[2_499_998, 2_499_999]]


def test_reserved_check_comes_before_reset(tmp_path, monkeypatch):
    def no_reset(self, *args, **kwargs):
        raise AssertionError("reset before the reserved check")

    monkeypatch.setattr(DreamNavEnv, "reset", no_reset)
    with pytest.raises(ValueError, match="reserved"):
        collect(tmp_path, EnvConfig(max_steps=5), "test", transitions=5, seed=500_000)


@pytest.mark.parametrize("seed", [-1, 1_000_000])
def test_an_out_of_range_seed_creates_nothing(tmp_path, seed):
    with pytest.raises(ValueError, match="layout index"):
        collect(tmp_path / "x", EnvConfig(max_steps=5), "train", transitions=5, seed=seed)
    assert not (tmp_path / "x").exists()
