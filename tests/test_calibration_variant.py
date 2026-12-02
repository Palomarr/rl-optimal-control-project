import importlib.util
import math
from pathlib import Path

import pytest
import torch


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V = load("calibration_variant")


def ckpt(**over):
    base = {"model": {"w": torch.arange(6.).reshape(2, 3), "b": torch.zeros(2)}, "config": {"d_model": 64},
            "collision_a": 0.418, "collision_b": -1.13, "risk_threshold": 0.4,
            "calibration": {"regime": "planner", "nan_masked": 0, "transitions": 10}}
    base.update(over)
    return base


def reload(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_variant_changes_only_the_threshold(tmp_path):
    torch.save(ckpt(), tmp_path / "src.pt")
    changed = V.write_variant(tmp_path / "src.pt", tmp_path / "v.pt")
    out = reload(tmp_path / "v.pt")
    assert changed == {"risk_threshold"}
    assert out["risk_threshold"] == 1.0 and isinstance(out["risk_threshold"], float)
    assert out["collision_a"] == 0.418 and out["collision_b"] == -1.13
    assert torch.equal(out["model"]["w"], torch.arange(6.).reshape(2, 3))
    assert V.differing_keys(reload(tmp_path / "src.pt"), out) == {"risk_threshold"}


def test_variant_threshold_argument(tmp_path):
    torch.save(ckpt(), tmp_path / "src.pt")
    V.write_variant(tmp_path / "src.pt", tmp_path / "v.pt", threshold=0.7)
    assert reload(tmp_path / "v.pt")["risk_threshold"] == 0.7


def test_variant_refuses_existing_output(tmp_path):
    torch.save(ckpt(), tmp_path / "src.pt")
    (tmp_path / "v.pt").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        V.write_variant(tmp_path / "src.pt", tmp_path / "v.pt")
    assert (tmp_path / "v.pt").read_bytes() == b"keep"


def test_variant_refuses_uncalibrated(tmp_path):
    source = ckpt()
    del source["collision_a"]
    torch.save(source, tmp_path / "src.pt")
    with pytest.raises(ValueError):
        V.write_variant(tmp_path / "src.pt", tmp_path / "v.pt")
    assert not (tmp_path / "v.pt").exists()


def test_differing_keys_sees_tensor_nested_and_missing_changes():
    a = ckpt()
    b = ckpt(model={"w": torch.arange(6.).reshape(2, 3) + 1e-6, "b": torch.zeros(2)})
    assert V.differing_keys(a, b) == {"model"}
    c = ckpt(calibration={"regime": "teacher", "nan_masked": 0, "transitions": 10})
    assert V.differing_keys(a, c) == {"calibration"}
    d = ckpt()
    del d["config"]
    assert V.differing_keys(a, d) == {"config"}
    e = ckpt(model={"w": torch.arange(6.).reshape(2, 3).double(), "b": torch.zeros(2)})
    assert V.differing_keys(a, e) == {"model"}
    assert V.differing_keys(a, ckpt()) == set()


def test_planner_calibration_problems():
    assert V.planner_calibration_problems(ckpt()) == []
    assert V.planner_calibration_problems(ckpt(calibration={"transitions": 10}))
    for bad in (dict(collision_a=0.0), dict(collision_a=-0.4), dict(collision_a=math.nan),
                dict(collision_a=None), dict(collision_b=math.inf), dict(risk_threshold=0.0),
                dict(risk_threshold=1.0), dict(risk_threshold=1.5), dict(risk_threshold=-0.2),
                dict(risk_threshold=math.nan)):
        assert V.planner_calibration_problems(ckpt(**bad)), bad
    assert V.planner_calibration_problems({"model": {}})
    for key in ("collision_b", "risk_threshold"):
        missing = ckpt()
        del missing[key]
        assert V.planner_calibration_problems(missing), key


def test_cli(tmp_path):
    torch.save(ckpt(), tmp_path / "src.pt")
    assert V.main([str(tmp_path / "src.pt"), str(tmp_path / "v.pt")]) == 0
    assert reload(tmp_path / "v.pt")["risk_threshold"] == 1.0
    assert V.main([str(tmp_path / "src.pt"), str(tmp_path / "w.pt"), "--threshold", "0.4"]) == 0


def test_cli_fails_when_more_or_nothing_changed(tmp_path, monkeypatch):
    torch.save(ckpt(), tmp_path / "src.pt")
    monkeypatch.setattr(V, "write_variant", lambda *a, **k: {"risk_threshold", "collision_b"})
    assert V.main([str(tmp_path / "src.pt"), str(tmp_path / "x.pt")]) == 1
    monkeypatch.setattr(V, "write_variant", lambda *a, **k: set())
    assert V.main([str(tmp_path / "src.pt"), str(tmp_path / "y.pt"), "--threshold", "1.0"]) == 1


# T5 mutant-battery additions (2026-12-01): the plan's 1e-6 fixture does not separate torch.equal from
# torch.allclose (the change at element 0 exceeds allclose's atol), so known-bad 3 survived.

def test_same_has_no_tolerance():
    a, b = torch.tensor([1000.0]), torch.tensor([1000.001])
    assert torch.allclose(a, b) and not torch.equal(a, b)
    assert not V.same(a, b)
    assert V.differing_keys(ckpt(model={"w": a}), ckpt(model={"w": b})) == {"model"}


def test_same_containers_are_strict():
    assert not V.same([1, 2], (1, 2))
    assert V.same([1, 2], [1, 2]) and V.same((1, 2), (1, 2))
    assert not V.same({"a": 1}, {"a": 1, "b": 2})
    assert not V.same({"a": 1, "b": 2}, {"a": 1})


# T5 review additions (2026-12-01)

def test_write_variant_verifies_the_file_on_disk(tmp_path, monkeypatch):
    torch.save(ckpt(), tmp_path / "src.pt")
    real = torch.save
    monkeypatch.setattr(V.torch, "save", lambda obj, f: real({k: v for k, v in obj.items() if k != "collision_b"}, f))
    assert V.write_variant(tmp_path / "src.pt", tmp_path / "v.pt") == {"risk_threshold", "collision_b"}


@pytest.mark.parametrize("bad", ["nan", "inf", "-0.2", "0"])
def test_cli_rejects_bad_threshold(tmp_path, bad):
    torch.save(ckpt(), tmp_path / "src.pt")
    assert V.main([str(tmp_path / "src.pt"), str(tmp_path / "v.pt"), "--threshold", bad]) == 2
    assert not (tmp_path / "v.pt").exists()


def test_cli_removes_output_when_more_changed(tmp_path, monkeypatch):
    torch.save(ckpt(), tmp_path / "src.pt")

    def fake(source, output, threshold=1.0):
        Path(output).write_bytes(b"bad")
        return {"risk_threshold", "collision_b"}

    monkeypatch.setattr(V, "write_variant", fake)
    assert V.main([str(tmp_path / "src.pt"), str(tmp_path / "x.pt")]) == 1
    assert not (tmp_path / "x.pt").exists()
