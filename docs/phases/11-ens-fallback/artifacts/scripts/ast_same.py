"""ast_same.py <rev> <path> <name>...: exit 0 iff, for each top-level def/class/assignment <name> in <path>,
ast.dump of the node at `git show <rev>:<path>` equals the working tree's (<path> is read relative to the
current directory, the git repo). Otherwise prints the first differing (or missing) name and exits 1."""
import ast
import subprocess
import sys
from pathlib import Path


def top_level(source):
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.setdefault(node.name, ast.dump(node))
            if isinstance(node, ast.ClassDef):  # phase 11 T1: methods as "Class.method"
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        found.setdefault(f"{node.name}.{item.name}", ast.dump(item))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    found.setdefault(target.id, ast.dump(node))
    return found


def main(rev, path, names):
    old = top_level(subprocess.run(["git", "show", f"{rev}:{path}"], check=True, capture_output=True,
                                   text=True, encoding="utf-8").stdout)
    new = top_level(Path(path).read_text(encoding="utf-8"))
    for name in names:
        if name not in old or name not in new or old[name] != new[name]:
            print(f"differs: {name}")
            return 1
    print(f"same: {' '.join(names)}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
