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
