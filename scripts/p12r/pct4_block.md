# Task: phase 12r cloud T4 — write `setup_cloud.sh` and `pull_cloud.sh`

Create exactly TWO files: `scripts/p12r/cloud/setup_cloud.sh` and `scripts/p12r/cloud/pull_cloud.sh` (bash,
LF line endings, first line `#!/bin/bash`, `set -uo pipefail`, NOT `set -e`). Do not create, edit or delete any
other file. Do not edit `tests/`, `docs/`, `dreamnav/`, `.claude/`, `scripts/p12r/cloud/cloud_lib.py`,
`scripts/p12r/cloud/train_cloud.sh`. Do not install anything. Do not run `setup_cloud.sh`.

The red tests are the last three tests of `tests/test_p12r_cloud_sh.py` (`test_pull_local_writes_pulled`,
`test_pull_mismatch_writes_nothing`, `test_bash_syntax`; already in the tree; do not edit). Your sandbox has
NO `rsync`, so the two pull tests cannot pass there: run only
`python3 -m pytest tests/test_p12r_cloud_sh.py -q -p no:cacheprovider -k bash_syntax`. The reviewer runs the
other two where rsync exists.

**HOW TO WORK.** Do not explore the repo. Write the two files exactly as specified below. Quote every
expansion. No `eval`, no `sudo`. Lines at most 120 characters. Run `bash -n` on both files.

## File 1: `scripts/p12r/cloud/pull_cloud.sh`

Runs on the PC. Usage: `pull_cloud.sh HOST PORT REMOTE_OUT LOCAL_OUT [once]`. Write it exactly like this:

```bash
#!/bin/bash
# Phase 12r: copy a run from the rented machine, verify it, and confirm with REMOTE_OUT/PULLED (spec 13).
# Usage: pull_cloud.sh HOST PORT REMOTE_OUT LOCAL_OUT [once]
set -uo pipefail
[ $# -ge 4 ] || { echo "usage: pull_cloud.sh HOST PORT REMOTE_OUT LOCAL_OUT [once]"; exit 2; }
HOST=$1; PORT=$2; REMOTE_OUT=$3; LOCAL_OUT=$4; MODE=${5:-}
WARNING="PULL WARNING: the machine is up and no training command is running (it is billing)"
if [ "${P12R_PULL_LOCAL:-0}" = 1 ]; then   # tests only: REMOTE_OUT is a local directory
  remote() { bash -c "$*"; }
  copy() { rsync -a --exclude resume.pt.tmp "$REMOTE_OUT/" "$LOCAL_OUT/"; }
else
  remote() { ssh -p "$PORT" -o ForwardAgent=no "root@$HOST" "$@"; }
  copy() {
    rsync -a --exclude resume.pt.tmp -e "ssh -p $PORT -o ForwardAgent=no" "root@$HOST:$REMOTE_OUT/" "$LOCAL_OUT/"
  }
fi
WROTE=0      # 1 once PULLED was written by this process
one_pass() { # returns 0 only when this pass verified the copy and wrote PULLED
  local sum ok=1
  if ! remote true; then
    echo "PULL machine unreachable"
    if [ "$WROTE" = 1 ]; then exit 0; fi
    return 1
  fi
  mkdir -p "$LOCAL_OUT"
  copy || { echo "PULL rsync failed"; return 1; }
  if [ -f "$LOCAL_OUT/MANIFEST.sha256" ]; then
    if (cd "$LOCAL_OUT" && sha256sum -c --quiet MANIFEST.sha256); then
      sum=$(sha256sum "$LOCAL_OUT/MANIFEST.sha256" | cut -d' ' -f1)
      if remote "echo $sum > '$REMOTE_OUT/PULLED'"; then
        WROTE=1; ok=0
        echo "PULL verified, PULLED written"
      fi
    else
      echo "PULL manifest mismatch"
    fi
  fi
  remote "pgrep -f '[d]reamnav.supermimic.runner'" > /dev/null 2>&1 || echo "$WARNING"
  return "$ok"
}
if [ "$MODE" = once ]; then
  one_pass
  exit $?
fi
while :; do
  one_pass
  sleep 1800
done
```

Rules that must hold: `PULLED` is written only AFTER `sha256sum -c` passed on the local copy; what is written
is the sha256 of the local `MANIFEST.sha256` file; `resume.pt.tmp` is never copied.

## File 2: `scripts/p12r/cloud/setup_cloud.sh`

Runs once on the rented machine as root, no arguments, safe to run again. Write it exactly like this:

```bash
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
```

## Finish

Run `bash -n` on both files and the one test named above; report the pytest summary line.

verify: python3 -m pytest tests/test_p12r_cloud_sh.py -q -p no:cacheprovider -k bash_syntax
