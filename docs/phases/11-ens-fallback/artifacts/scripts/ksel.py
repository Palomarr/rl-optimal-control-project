"""ksel.py [--pair RUN_JSON ARTIFACT_JSON]: print the frozen Ksel (plan T5, rev 2 A6).
Default: RUN_JSON = runs/phase11/k0/ksel.json; the artifact is `git show <KSEL>:docs/phases/11-ens-fallback/artifacts/ksel.json`
with KSEL the commit hard-coded below when T9 closes (NONE until then -> exit 4; must be an ancestor of HEAD). --pair compares two files instead
(known-good / known-bad fixtures only). Exit 4 unless both exist, are byte-equal, parse as JSON and "ksel" is int 1 or 2."""
import json
import subprocess
import sys
from pathlib import Path

KSEL = "6fc1e27889921b242b2ae8e76f72d5ed65e7b68d"
RUN = Path("runs/phase11/k0/ksel.json")
ART = "docs/phases/11-ens-fallback/artifacts/ksel.json"


def refuse(why):
    print(f"ksel: {why}", file=sys.stderr)
    sys.exit(4)


def main(argv):
    if argv[:1] == ["--pair"]:
        if len(argv) != 3:
            refuse("usage: ksel.py [--pair RUN_JSON ARTIFACT_JSON]")
        run_path, art_path = Path(argv[1]), Path(argv[2])
        if not art_path.is_file():
            refuse(f"{art_path} missing")
        art = art_path.read_bytes()
    elif not argv:
        run_path = RUN
        if KSEL == "NONE":
            refuse("KSEL commit not set (T9 not closed)")
        if subprocess.run(["git", "merge-base", "--is-ancestor", KSEL, "HEAD"], capture_output=True).returncode != 0:
            refuse(f"KSEL {KSEL} is not an ancestor of HEAD")
        shown = subprocess.run(["git", "show", f"{KSEL}:{ART}"], capture_output=True)
        if shown.returncode != 0:
            refuse(f"git show {KSEL}:{ART} failed")
        art = shown.stdout
    else:
        refuse("usage: ksel.py [--pair RUN_JSON ARTIFACT_JSON]")
    if not run_path.is_file():
        refuse(f"{run_path} missing")
    run = run_path.read_bytes()
    if run != art:
        refuse("run ksel.json differs from the committed artifact")
    try:
        k = json.loads(run)["ksel"]
    except (ValueError, KeyError, TypeError):
        refuse("ksel.json has no readable ksel")
    if type(k) is not int or k not in (1, 2):
        refuse(f"ksel {k!r} not in {{1, 2}}")
    print(k)


if __name__ == "__main__":
    main(sys.argv[1:])
