"""t1_smoke_check.py NEW OUT [--zero]: NEW/episodes.csv must carry `quorum_rescues` as its LAST column (each value an
integer >= 0; with --zero, every value 0). Writes OUT/episodes.csv = NEW's with that column dropped and copies
NEW/steps.csv to OUT, so `compare_golden.py REF OUT` compares everything else. Prints per-episode
success/collision/timeout, fallbacks_no_valid and quorum_rescues. Exit 0 ok; 1 check failed; 2 usage."""
import csv
import shutil
import sys
from pathlib import Path


def main(argv):
    if len(argv) not in (2, 3) or (len(argv) == 3 and argv[2] != "--zero"):
        print(__doc__)
        return 2
    new, out, zero = Path(argv[0]), Path(argv[1]), len(argv) == 3
    with open(new / "episodes.csv", newline="") as handle:
        reader = csv.DictReader(handle)
        names, rows = list(reader.fieldnames), list(reader)
    if not names or names[-1] != "quorum_rescues":
        print(f"FAIL: last column is {names[-1] if names else None!r}, not 'quorum_rescues'")
        return 1
    values = [row["quorum_rescues"] for row in rows]
    if not rows or not all(v.isdigit() for v in values):
        print(f"FAIL: quorum_rescues not non-negative integers: {values}")
        return 1
    for row in rows:
        print(f"layout {row['layout_id']}: success={row['success']} collision={row['collision']} "
              f"timeout={row['timeout']} fallbacks_no_valid={row['fallbacks_no_valid']} quorum_rescues={row['quorum_rescues']}")
    if zero and any(int(v) != 0 for v in values):
        print(f"FAIL: --zero but quorum_rescues = {values}")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "episodes.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names[:-1], extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(new / "steps.csv", out / "steps.csv")
    print(f"ok: {len(rows)} episodes, quorum_rescues {values}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
