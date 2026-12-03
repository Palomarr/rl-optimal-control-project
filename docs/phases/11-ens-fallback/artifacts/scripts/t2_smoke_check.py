"""t2_smoke_check.py FLIGHT MEMBERS: checks FLIGHT/validity.csv against FLIGHT/episodes.csv and FLIGHT/steps.csv.
- header == ["episode", "layout_id"] + dreamnav.planner.validity_columns(MEMBERS);
- per episode (episodes.csv order = episode index), validity rows == fallbacks_no_valid, layout_id matches;
- every row's (episode, step) is a steps.csv row whose raw_a0..raw_a3 are all zero.
Prints per-episode counts, the non-empty-union fraction (n_any >= 1) per episode and the distribution of
m*_hover_fail_k (first D0 look; not a gate). Exit 0 ok; 1 a check failed; 2 usage."""
import csv
import sys
from collections import Counter
from pathlib import Path

from dreamnav.planner import validity_columns

RAW = ["raw_a0", "raw_a1", "raw_a2", "raw_a3"]


def read(path):
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def main(flight, members):
    flight, bad = Path(flight), 0
    header, rows = read(flight / "validity.csv")
    expected = ["episode", "layout_id"] + validity_columns(members)
    if header != expected:
        print(f"FAIL header: {header[:8]}... != {expected[:8]}..."); return 1
    _, episodes = read(flight / "episodes.csv")
    _, steps = read(flight / "steps.csv")
    zero = {(s["episode"], s["step"]) for s in steps if all(float(s[c]) == 0.0 for c in RAW)}
    by_episode = {}
    for row in rows:
        by_episode.setdefault(row["episode"], []).append(row)
    if set(by_episode) - {str(i) for i in range(len(episodes))}:
        print(f"FAIL unknown episodes {sorted(set(by_episode))}"); bad = 1
    for index, episode in enumerate(episodes):
        mine = by_episode.get(str(index), [])
        want = int(episode["fallbacks_no_valid"])
        layouts = {r["layout_id"] for r in mine}
        not_zero = [r["step"] for r in mine if (str(index), r["step"]) not in zero]
        nonempty = sum(int(r["n_any"]) >= 1 for r in mine)
        hover = Counter(int(r[f"m{m}_hover_fail_k"]) for r in mine for m in range(members))
        ok = len(mine) == want and layouts <= {episode["layout_id"]} and not not_zero
        bad |= not ok
        print(f"episode {index} layout {episode['layout_id']}: rows {len(mine)} fallbacks_no_valid {want} "
              f"steps_not_zero {not_zero[:5]} non_empty {nonempty}/{len(mine)} hover_fail_k {dict(sorted(hover.items()))}"
              f"{'' if ok else '  FAIL'}")
    return int(bad)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(2)
    sys.exit(main(sys.argv[1], int(sys.argv[2])))
