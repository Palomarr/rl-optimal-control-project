import ast
from pathlib import Path

FORBIDDEN = {"obstacles", "paths", "gates", "_boxes"}
ROOT = Path(__file__).parents[1] / "dreamnav"


def forbidden_attributes(source, class_name):
    tree = ast.parse(source)
    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == class_name]
    assert len(classes) == 1
    return sorted({node.attr for node in ast.walk(classes[0]) if isinstance(node, ast.Attribute)} & FORBIDDEN)


def test_the_scan_catches_a_known_bad_class_and_passes_a_known_good_one():
    bad = "class Controller:\n    def act(self, obs):\n        return len(self.env.obstacles) + len(env.paths)\n"
    good = "class Controller:\n    def act(self, obs):\n        return obs\n\ndef plot(env):\n    return env.obstacles\n"
    assert forbidden_attributes(bad, "Controller") == ["obstacles", "paths"]
    assert forbidden_attributes(good, "Controller") == []


def test_controller_and_planner_never_read_the_map():
    assert forbidden_attributes((ROOT / "evaluate.py").read_text(), "Controller") == []
    assert forbidden_attributes((ROOT / "planner.py").read_text(), "CEMPlanner") == []
