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


def position_subscripts(source, class_name):
    tree = ast.parse(source)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Subscript) and isinstance(inner.slice, ast.Constant)
                        and inner.slice.value == "position"):
                    found.append(inner.lineno)
                elif isinstance(inner, ast.Attribute) and inner.attr == "paths":
                    found.append(inner.lineno)
                elif (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
                      and inner.func.attr == "get" and inner.args and isinstance(inner.args[0], ast.Constant)
                      and inner.args[0].value == "position"):
                    found.append(inner.lineno)
    return found


def test_position_guard_known_good_and_known_bad():
    good = "class Controller:\n    def act(self, obs, info):\n        return obs\n"
    bads = ["class Controller:\n    def act(self, obs, info):\n        return info['position']\n",
            "class Controller:\n    def act(self, obs, info):\n        return info.get('position')\n",
            "class Controller:\n    def act(self, obs, env):\n        return env.paths\n"]
    assert position_subscripts(good, "Controller") == []
    for bad in bads:
        assert position_subscripts(bad, "Controller") == [3]
    assert position_subscripts(bads[0], "Other") == []


def test_controllers_do_not_read_true_position():
    root = Path(__file__).parents[1] / "dreamnav"
    assert position_subscripts((root / "evaluate.py").read_text(), "Controller") == []
    assert position_subscripts((root / "planner.py").read_text(), "CEMPlanner") == []
