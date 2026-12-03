"""t9_ksel_fixtures.py DEST: build k0_select.py fixture roots under DEST from phase 10 ens-{a,c}-B (run from repo root).
Each K flight = AND episodes.csv with an outcome edit, summary.json copied, steps.csv symlinked to AND's (so the
prefix step passes for real). Edits: same; t2s = every timeout -> success; t2c = every timeout -> collision.
AND: E-a 125/17/8, E-c 123/20/7 -> same 248/37/15, t2s 263/37/0, t2c 248/52/0 (S/C/T summed).
Fixture -> (K2 edit, K1 edit, k_select expectation):"""
import csv
import shutil
import sys
from pathlib import Path

R10 = Path("runs/phase10").resolve()
FIX = {"k1wins": ("same", "t2s", 1),   # S1 263 > S2 248
       "k2wins": ("t2s", "same", 2),   # S2 263 > S1 248
       "tie_c": ("t2c", "same", 1),    # S tie 248; C1 37 < C2 52
       "tie_all": ("same", "same", 2),  # S tie, C tie -> 2
       "badprefix": ("same", "t2s", 1)}  # as k1wins, but ens-a-K1/steps.csv has one edited pre-zero cell


def edit(rows, how):
    for row in rows:
        if how != "same" and row["timeout"] == "True":
            row["timeout"] = "False"
            row["success" if how == "t2s" else "collision"] = "True"
    return rows


def build(dest):
    for fx, (e2, e1, _) in FIX.items():
        for k, how in (("K2", e2), ("K1", e1)):
            for ens in ("a", "c"):
                src, out = R10 / f"ens-{ens}-B", dest / fx / f"ens-{ens}-{k}"
                out.mkdir(parents=True)
                rows = list(csv.DictReader(open(src / "episodes.csv", newline="")))
                with open(out / "episodes.csv", "w", newline="") as handle:
                    w = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(edit(rows, how))
                shutil.copy(src / "summary.json", out / "summary.json")
                if fx == "badprefix" and (ens, k) == ("a", "K1"):
                    lines = open(src / "steps.csv").read().split("\n")
                    head = lines[0].split(",")
                    cells = lines[1].split(",")
                    cells[head.index("raw_a0")] = "9.0"
                    lines[1] = ",".join(cells)
                    (out / "steps.csv").write_text("\n".join(lines))
                else:
                    (out / "steps.csv").symlink_to(src / "steps.csv")
    for fx, (_, _, want) in FIX.items():
        print(f"{fx} {want}")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
