import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from dreamnav.config import EnvConfig


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


merge_episodes, check_ranges, prescan = load("merge_episodes"), load("check_ranges"), load("prescan_layouts")


def make_set(directory, ids, split="train", scenario="sparse", files=True, **manifest):
    directory.mkdir(parents=True)
    if files:
        for n, layout_id in enumerate(ids):
            np.savez(directory / f"episode-{n:06d}.npz", actions=np.zeros((5, 4), dtype=np.float32),
                     layout_id=np.array(layout_id))
    base = {"schema_version": 3, "split": split, "env_config": asdict(EnvConfig(scenario=scenario)), "seed": 0,
            "pilot": "mix", "transitions": 5 * len(ids), "requested_transitions": 5, "episodes": len(ids),
            "collision_episodes": 1, "success_episodes": len(ids) - 1, "timeout_episodes": 0,
            "transitions_by_pilot": {"risky": 5 * len(ids)}, "seconds": 1.5,
            "mix": {"pilots": [["risky", 1.0]], "scenario": scenario, "layout_ranges": [[ids[0], ids[-1]]]},
            "eval_only": False, "complete": True}
    (directory / "manifest.json").write_text(json.dumps(base | manifest))
    return directory


def test_merge_renumbers_and_sums(tmp_path):
    a = make_set(tmp_path / "a/train", [100, 101, 102])
    b = make_set(tmp_path / "b/train", [200, 201], transitions_by_pilot={"risky": 4, "yaw": 6})
    manifest = merge_episodes.merge([b, a], tmp_path / "m/train")
    files = sorted((tmp_path / "m/train").glob("episode-*.npz"))
    assert [f.name for f in files] == [f"episode-{n:06d}.npz" for n in range(5)]
    assert [int(np.load(f)["layout_id"]) for f in files] == [200, 201, 100, 101, 102]
    assert manifest == json.loads((tmp_path / "m/train/manifest.json").read_text())
    assert [manifest[k] for k in ("schema_version", "split", "seed", "transitions", "requested_transitions",
                                  "episodes", "collision_episodes", "success_episodes", "timeout_episodes",
                                  "seconds", "eval_only", "complete")] == [3, "train", None, 25, 10, 5, 2, 3, 0, 3.0, False, True]
    assert manifest["transitions_by_pilot"] == {"risky": 19, "yaw": 6}
    assert manifest["mix"] == {"pilots": [["risky", 1.0]], "scenario": "sparse",
                               "layout_ranges": [[200, 201], [100, 102]]}
    assert manifest["merged_from"] == [str(b), str(a)]
    assert manifest["env_config"] == asdict(EnvConfig()) and manifest["pilot"] == "mix"
    assert merge_episodes.main([str(a), str(b), "--output", str(tmp_path / "m2/train")]) == 0
    c = make_set(tmp_path / "c/train", [300], eval_only=True, requested_transitions=None)
    third = merge_episodes.merge([a, c], tmp_path / "m3/train")
    assert [third["eval_only"], third["complete"], third["requested_transitions"]] == [True, True, 5]


def test_merge_refusals(tmp_path):
    a = make_set(tmp_path / "a/train", [100, 101])
    cases = {
        "duplicate": make_set(tmp_path / "dup/train", [101, 102]),
        "split": make_set(tmp_path / "val/val", [1_000_100], split="val"),
        "scenario": make_set(tmp_path / "ch/train", [300], scenario="challenge"),
        "pilots": make_set(tmp_path / "p/train", [400], mix={"pilots": [["yaw", 1.0]], "scenario": "sparse",
                                                             "layout_ranges": [[400, 400]]}),
        "empty": make_set(tmp_path / "e/train", [500], files=False),
        "incomplete": make_set(tmp_path / "i/train", [700], complete=False),
    }
    for name, other in cases.items():
        with pytest.raises(ValueError):
            merge_episodes.merge([a, other], tmp_path / f"out-{name}/train")
        assert not (tmp_path / f"out-{name}").exists(), name
    old = make_set(tmp_path / "old/train", [600])
    legacy = json.loads((old / "manifest.json").read_text())
    del legacy["mix"]
    (old / "manifest.json").write_text(json.dumps(legacy))
    with pytest.raises(ValueError):
        merge_episodes.merge([a, old], tmp_path / "out-old/train")
    (tmp_path / "nomanifest/train").mkdir(parents=True)
    with pytest.raises(ValueError):
        merge_episodes.merge([a, tmp_path / "nomanifest/train"], tmp_path / "out-nm/train")
    merge_episodes.merge([a], tmp_path / "full/train")
    with pytest.raises(ValueError):
        merge_episodes.merge([a], tmp_path / "full/train")
    assert merge_episodes.main([str(a), str(cases["duplicate"]), "--output", str(tmp_path / "out-main/train")]) == 1


def problems(root, retired=()):
    return check_ranges.find_problems(check_ranges.collect_entries(root, retired), check_ranges.collect_planned(root))


def test_ranges_clean_cases(tmp_path):
    root = tmp_path / "data"
    make_set(root / "a/train", [100, 101, 102])
    make_set(root / "b/train", [100, 101, 102], scenario="challenge")            # same ids, other scenario
    make_set(root / "c/train", [103, 104])
    make_set(root / "v/val", [1_000_100], split="val")
    old = make_set(root / "old/test", [2_000_000, 2_000_001, 2_000_002], split="test", files=False)
    legacy = json.loads((old / "manifest.json").read_text())
    del legacy["mix"]                                                             # schema <= 2: seed + episodes
    (old / "manifest.json").write_text(json.dumps(legacy))
    entries = check_ranges.collect_entries(root)
    assert [e["path"] for e in entries] == [str(root / p) for p in ("a/train", "b/train", "c/train", "old/test", "v/val")]
    by_path = {e["path"]: e for e in entries}
    assert by_path[str(root / "old/test")]["ranges"] == [[2_000_000, 2_000_002]]
    assert by_path[str(root / "old/test")]["file_ids"] is None
    assert [by_path[str(root / p)]["legacy"] for p in ("old/test", "a/train")] == [True, False]
    assert by_path[str(root / "a/train")]["file_ids"] == [100, 101, 102]
    assert by_path[str(root / "b/train")]["scenario"] == "challenge" and not by_path[str(root / "a/train")]["retired"]
    assert check_ranges.find_problems(entries) == []
    assert check_ranges.main([str(root)]) == 0


@pytest.mark.parametrize("build, words", [
    (lambda r: (make_set(r / "a/train", [100, 101, 102]), make_set(r / "b/train", [102, 103])), ["a/train", "b/train"]),
    (lambda r: make_set(r / "x/test", [2_499_999, 2_500_000], split="test"), ["x/test", "reserved"]),
    (lambda r: make_set(r / "y/val", [999_999, 1_000_000], split="val"), ["y/val"]),
    (lambda r: make_set(r / "z/train", [100, 101, 103]), ["z/train"]),               # files disagree with the range
    (lambda r: make_set(r / "w/train", [100, 101], mix={"pilots": [], "scenario": "sparse",
                                                        "layout_ranges": [[100, 101], [101, 101]]}), ["w/train"]),
    (lambda r: make_set(r / "q/train", [100, 101], mix={"pilots": [], "scenario": "sparse",
                                                        "layout_ranges": [[101, 100]]}), ["q/train"]),
])
def test_ranges_problems(tmp_path, build, words):
    root = tmp_path / "data"
    build(root)
    found = problems(root)
    assert found and all(any(word in line.replace("\\", "/") for line in found) for word in words)
    assert check_ranges.main([str(root)]) == 1


def legacy_set(directory, ids, **manifest):                  # schema <= 2: no mix, range from seed + episodes
    make_set(directory, ids, seed=ids[0], **manifest)
    saved = json.loads((directory / "manifest.json").read_text())
    del saved["mix"]
    (directory / "manifest.json").write_text(json.dumps(saved))
    return directory


def norm(lines):
    return [line.replace("\\", "/") for line in lines]


def test_retired_ranges_stay_in_the_overlap_check(tmp_path):
    root = tmp_path / "data"
    legacy_set(root / "local/train", [100, 101])
    legacy_set(root / "gone/train", [100, 101, 102], files=False)             # retired: manifest only
    assert problems(root)                                                     # two live sets on the same layouts
    assert problems(root, [root / "gone"]) == []                              # retired against a pre-schema-3 set
    assert check_ranges.main([str(root), "--retired", str(root / "gone")]) == 0
    make_set(root / "gone2/train", [100, 101], files=False)                   # schema 3: only "both retired"
    make_set(root / "gone3/train", [100, 101], files=False)                   # can excuse this pair
    retired = [root / "gone", root / "gone2", root / "gone3"]
    assert problems(root, retired) == []
    make_set(root / "new/train", [102, 103])                                  # a new set on a retired layout
    found = norm(problems(root, retired))
    assert len(found) == 1 and "gone/train" in found[0] and "new/train" in found[0]
    assert check_ranges.main([str(root), "--retired", *map(str, retired)]) == 1
    make_set(root / "gone/test", [2_500_000], split="test", files=False)
    assert len(problems(root, retired)) == 2          # retired sets answer for the reservation


def test_retired_directories_hold_no_episode_files(tmp_path):
    root = tmp_path / "data"
    make_set(root / "kept/train", [500, 501])
    assert problems(root) == []
    found = norm(problems(root, [root / "kept"]))
    assert len(found) == 1 and "kept/train" in found[0] and "retired" in found[0] and "episode files" in found[0]


def test_a_retired_directory_must_still_have_its_manifests(tmp_path, capsys):
    root = tmp_path / "data"
    make_set(root / "a/train", [100])
    (root / "emptied").mkdir()
    for missing in (root / "nowhere", root / "emptied", tmp_path / "outside"):
        with pytest.raises(ValueError, match="retired"):
            check_ranges.collect_entries(root, [missing])
    assert check_ranges.main([str(root), "--retired", str(root / "nowhere")]) == 1
    assert "error:" in capsys.readouterr().out


def test_retired_is_by_directory_not_by_name_prefix(tmp_path):
    root = tmp_path / "data"
    legacy_set(root / "flights/train", [100, 101], files=False)
    legacy_set(root / "flights-local/train", [100, 101])
    make_set(root / "other/train", [101, 102])
    entries = check_ranges.collect_entries(root, [root / "flights"])
    assert [e["path"] for e in entries] == [str(root / p) for p in ("flights/train", "flights-local/train", "other/train")]
    assert [e["retired"] for e in entries] == [True, False, False]
    assert [e["legacy"] for e in entries] == [True, True, False]
    assert len(check_ranges.find_problems(entries)) == 2                          # other against each of the two


def entry(ranges, file_ids=None, split="train"):
    return {"path": "data/x/" + split, "split": split, "scenario": "sparse", "ranges": ranges, "retired": False,
            "legacy": False, "file_ids": file_ids}


@pytest.mark.parametrize("ranges, file_ids, count", [
    ([[10, 20], [20, 30]], None, 1),                       # problem 4 alone: shared endpoint
    ([[5, 4]], None, 1),                                   # problem 1 alone: first > last
    ([[999_999, 1_000_000]], None, 1),                     # problem 1 alone: leaves the train block
    ([[10, 11], [11, 12]], [10, 11, 12], 2),               # problems 3 and 4: covered ids are [10, 11, 11, 12]
    ([[10, 12]], [10, 11, 12], 0),
])
def test_range_problems_one_at_a_time(ranges, file_ids, count):
    found = check_ranges.find_problems([entry(ranges, file_ids)])
    assert len(found) == count and all("data/x/train" in line for line in found)


FINAL = {"name": "E1 final courses", "first": 2_450_000, "last": 2_450_099, "scenarios": ["sparse", "challenge"]}


def write_planned(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    (root / "planned-ranges.json").write_text(json.dumps(rows))


def test_ranges_promised_to_a_later_stage_are_protected(tmp_path):    # name without "planned": tmp_path would match
    root = tmp_path / "data"
    make_set(root / "tc/test", [2_449_998, 2_449_999], split="test", scenario="challenge")
    make_set(root / "after/test", [2_450_100], split="test", scenario="challenge")
    assert check_ranges.collect_planned(root) == []                           # no file: nothing is planned
    write_planned(root, [FINAL])
    assert check_ranges.collect_planned(root) == [FINAL]
    assert problems(root) == [] and check_ranges.main([str(root)]) == 0       # both neighbours touch, neither enters
    make_set(root / "top/test", [2_450_000], split="test", scenario="challenge")   # a top-up's "next free index"
    found = norm(problems(root))
    assert len(found) == 1 and "top/test" in found[0] and "planned" in found[0] and "E1 final courses" in found[0]
    assert check_ranges.main([str(root)]) == 1
    assert check_ranges.find_problems(check_ranges.collect_entries(root)) == []    # the list is what protects it
    make_set(root / "end/test", [2_450_099], split="test")                    # last planned id, other listed scenario
    assert len(problems(root)) == 2
    write_planned(root, [dict(FINAL, scenarios=["challenge"])])
    found = norm(problems(root))
    assert len(found) == 1 and "top/test" in found[0]                         # sparse is not planned there now
    write_planned(root, [dict(FINAL, scenarios=["challenge"]), dict(FINAL, name="second", first=2_449_999)])
    found = norm(problems(root))                                              # one line per (entry, row) pair
    assert len(found) == 4 and sum("second" in line for line in found) == 3 and sum("tc/test" in line for line in found) == 1


def test_retired_and_legacy_sets_answer_for_planned_ranges(tmp_path):
    root = tmp_path / "data"
    write_planned(root, [FINAL])
    old = make_set(root / "old/test", [2_450_050], split="test", seed=450_050)   # schema <= 2: offset + seed
    saved = json.loads((old / "manifest.json").read_text())
    del saved["mix"]
    (old / "manifest.json").write_text(json.dumps(saved))
    make_set(root / "gone/test", [2_450_060], split="test", files=False)
    found = norm(problems(root, [root / "gone"]))
    assert len(found) == 2 and all("planned" in line for line in found)
    assert "gone/test" in found[0] and "old/test" in found[1]


@pytest.mark.parametrize("content", [
    {"name": "x", "first": 1, "last": 2, "scenarios": ["sparse"]},                      # not a list
    ["x"],                                                                               # row is not an object
    [{"name": "x", "first": 1, "last": 2}],                                              # a key is missing
    [{"name": "x", "first": 1, "last": 2, "scenarios": ["sparse"], "split": "val"}],     # an extra key
    [{"name": "x", "first": 3, "last": 2, "scenarios": ["sparse"]}],                     # first > last
    [{"name": "x", "first": "1", "last": 2, "scenarios": ["sparse"]}],
    [{"name": "x", "first": 1, "last": True, "scenarios": ["sparse"]}],
    [{"name": "x", "first": 1, "last": 2, "scenarios": []}],
    [{"name": "x", "first": 1, "last": 2, "scenarios": "sparse"}],
    [{"name": 5, "first": 1, "last": 2, "scenarios": ["sparse"]}],
])
def test_a_malformed_planned_file_is_an_error(tmp_path, capsys, content):
    root = tmp_path / "data"
    make_set(root / "a/train", [100])
    write_planned(root, content)
    with pytest.raises(ValueError, match="planned-ranges.json"):
        check_ranges.collect_planned(root)
    assert check_ranges.main([str(root)]) == 1
    assert "error:" in capsys.readouterr().out


def test_a_single_id_planned_range_is_valid(tmp_path):
    root = tmp_path / "data"
    row = {"name": "one", "first": 100, "last": 100, "scenarios": ["sparse"]}
    write_planned(root, [row])
    make_set(root / "a/train", [99, 100])
    assert check_ranges.collect_planned(root) == [row] and len(problems(root)) == 1


def test_prescan_main_fails_without_a_span(monkeypatch, capsys):
    import dreamnav.layouts as layouts_module

    def never(layout_id):
        raise RuntimeError("no layout")

    monkeypatch.setattr(layouts_module, "challenge_layout", never)
    assert prescan.main(["--split", "train", "--start", "900000", "--count", "3", "--search", "0"]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["span_start"] is None and printed["failed"] == [900_000]


def test_prescan_finds_the_first_failure_free_span():
    def generate(layout_id):
        if layout_id in (1_000_105, 1_000_130):
            raise RuntimeError("no layout")

    assert prescan.first_generable_span("val", 100, 5, 1000, generate) == (100, [])
    assert prescan.first_generable_span("val", 100, 6, 1000, generate) == (106, [105])
    assert prescan.first_generable_span("val", 100, 24, 1000, generate) == (106, [105])
    assert prescan.first_generable_span("val", 100, 25, 1000, generate) == (131, [105, 130])
    assert prescan.first_generable_span("val", 100, 6, 5, generate) == (None, [105])
    assert prescan.first_generable_span("val", 100, 6, 6, generate) == (106, [105])
    assert prescan.first_generable_span("train", 100, 50, 10, generate) == (100, [])


def test_prescan_main_on_real_layouts(capsys):
    assert prescan.main(["--split", "train", "--start", "900000", "--count", "3"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["span_start"] is not None and printed["count"] == 3 and printed["split"] == "train"
