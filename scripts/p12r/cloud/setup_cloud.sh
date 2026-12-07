#!/bin/bash
# Phase 12r: one-time setup of the rented A100 machine (spec 13.9). Run as root, no arguments; safe to rerun.
set -uo pipefail
W=/root/autodl-tmp
REPO=$W/repo
VENV=$W/venv
POOLS=$W/pools
URL=https://github.com/Palomarr/rl-optimal-control-project.git
BRANCH=yikai-supermimic
LOCK=$REPO/scripts/p12r/cloud/requirements.lock
ok() { echo "SETUP $1 ok"; }
die() { echo "SETUP $1 FAILED"; exit 1; }

# 1. tools
NEED=()
for t in tmux rsync gcc git; do command -v "$t" > /dev/null || NEED+=("$t"); done
if [ "${#NEED[@]}" -gt 0 ]; then
  apt-get update && apt-get install -y "${NEED[@]}" || die tools
fi
ok tools

# 2. repo and python environment
if [ -f /etc/network_turbo ]; then set +u; source /etc/network_turbo; set -u; fi
if [ ! -d "$REPO/.git" ]; then git clone "$URL" "$REPO" || die clone; fi
git -C "$REPO" checkout "$BRANCH" || die checkout
ok repo
if [ ! -x "$VENV/bin/python" ]; then python3.12 -m venv "$VENV" || die venv; fi
"$VENV/bin/pip" install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0 || die torch
grep -v -e '^torch==' -e ' @ file://' "$LOCK" > /root/p12r-requirements.txt || die lock
"$VENV/bin/pip" install -r /root/p12r-requirements.txt || die requirements
unset http_proxy https_proxy
ok venv

# 3. installed versions against the lock file (reported, not a failure)
"$VENV/bin/pip" freeze | diff - "$LOCK" > /root/p12r-freeze-diff.txt
echo "SETUP freeze: $(grep -c '^[<>]' /root/p12r-freeze-diff.txt) differing lines in /root/p12r-freeze-diff.txt"

# 4. pools
if [ ! -f "$POOLS/train.pt" ] || [ ! -f "$POOLS/score.pt" ]; then
  (cd "$REPO" && PYTHONPATH="$REPO" "$VENV/bin/python" scripts/p12r/timing_probe.py --build-pools --pools "$POOLS") \
    || die pools
fi
sha256sum "$POOLS/train.pt" "$POOLS/score.pt" || die pools
ok pools
