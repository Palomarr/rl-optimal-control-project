#!/usr/bin/env bash
# usage (Git Bash): bash unpark.sh — restores data/ runs/ parked by qwen_run.sh after a kill -9 or crash.
# parked and absent from the repo -> mv -T back and verify; parked AND present -> exit 4 naming it (never
# merges, nothing moved); neither -> nothing. Then git reset data runs .claude and the HEAD checks.
set -u
REPO="C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
PARK="C:/Users/Palomar/p12r-parked"
SENT="runs/world-v2-matrix/mixed+mpc-lead5/seed0/world-cal.pt"
cd "$REPO" || exit 3
for d in data runs; do
  if [ -e "$PARK/$d" ] && [ -e "$d" ]; then echo "REFUSED: $d is both parked ($PARK/$d) and present in the repo; resolve by hand"; exit 4; fi
done
bad=0
for d in data runs; do
  [ -e "$PARK/$d" ] || continue
  mv -T "$PARK/$d" "$d"
  if [ ! -e "$PARK/$d" ] && [ -d "$d" ]; then echo "unparked $d"; else echo "FAILED: $d not restored"; bad=1; fi
done
git reset -q -- data runs .claude 2>/dev/null
for d in data runs; do [ -d "$d" ] || { echo "FAILED: $d/ missing"; bad=1; }; done
git diff --quiet HEAD -- data runs || { echo "FAILED: data/ or runs/ differs from HEAD"; bad=1; }
git diff --cached --quiet || { echo "FAILED: index not empty"; bad=1; }
[ -f "$SENT" ] && echo "sentinel sha256 $(sha256sum "$SENT" | cut -c1-16)" || { echo "FAILED: sentinel missing"; bad=1; }
[ $bad -eq 0 ] && { echo "unpark: ok"; exit 0; }
exit 5
