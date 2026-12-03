#!/usr/bin/env bash
# usage (Git Bash, always via the Bash tool's run_in_background): bash qwen_run.sh <block.md>
# The only way phase 11 delegates to Qwen. Parks data/ and runs/ WHOLE outside the mount by same-volume
# rename (mv -T) to C:/Users/Palomar/p11-parked/{data,runs}, runs qwen-delegate.sh, then restores them
# (trap restore EXIT INT TERM), quarantines any data/ or runs/ the delegate created, undoes the delegate's
# `git add -AN` on data runs .claude, and fails hard (exit 5) unless both dirs are back, equal to HEAD,
# the index is empty and the sentinel checkpoint's sha256 is unchanged.
set -u
REPO="C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
PARK="C:/Users/Palomar/p11-parked"
SENT="runs/phase10/ens/E-a/ensemble.json"
[ $# -eq 1 ] && [ -f "$1" ] || { echo "usage: qwen_run.sh <block.md>"; exit 2; }
BLOCK=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$REPO" || exit 3

# ---- pre-checks (nothing moved yet) ----
git diff --cached --quiet || { echo "REFUSED: index not empty before delegation"; exit 3; }
git diff --quiet HEAD -- data runs || { echo "REFUSED: data/ or runs/ differs from HEAD"; exit 3; }
procs=$(wsl -d Ubuntu -- pgrep -f "dreamnav" 2>/dev/null)
[ -z "$procs" ] || { echo "REFUSED: a dreamnav process is running ($(echo $procs))"; exit 3; }
for d in data runs; do
  [ -e "$PARK/$d" ] && { echo "REFUSED: $PARK/$d exists: a previous run did not restore (run unpark.sh)"; exit 3; }
  [ -d "$d" ] || { echo "REFUSED: $d/ missing from the repo"; exit 3; }
done
[ -f "$SENT" ] || { echo "REFUSED: sentinel $SENT missing"; exit 3; }
SHA0=$(sha256sum "$SENT" | cut -c1-64)

bad=0; rc=143; override=""; child=""; pg=""; done_restore=0
check_moved() {  # src dst
  if [ ! -e "$1" ] && [ -d "$2" ]; then return 0; fi
  echo "FAILED: mv $1 -> $2 did not complete"; bad=1; return 1
}
restore() {
  trap - EXIT INT TERM
  [ $done_restore -eq 1 ] && return; done_restore=1
  if [ -n "$pg" ]; then                    # the delegate is its own process group (set -m): kill the whole group,
    [ -n "$child" ] && echo "restore: stopping delegate process group $pg"   # also after a normal exit (stragglers)
    kill -TERM -- "-$pg" 2>/dev/null; [ -n "$child" ] && wait "$child" 2>/dev/null
    sleep 1; kill -KILL -- "-$pg" 2>/dev/null
  fi
  # a docker sandbox outlives its killed CLI: stop any qwen-bon* container still running
  local c; for c in $(docker ps -q --filter name=qwen-bon 2>/dev/null); do echo "restore: docker kill $c"; docker kill "$c" >/dev/null 2>&1; done
  local q="$PARK/created-$(date +%s)" d
  for d in data runs; do
    [ -e "$PARK/$d" ] || continue            # moves back only what is parked
    if [ -e "$d" ]; then                     # parked, yet present: the delegate created it
      mkdir -p "$q"
      mv -T "$d" "$q/$d" && check_moved "$d" "$q/$d" || { bad=1; echo "FAILED: cannot quarantine $d; $PARK/$d left parked"; continue; }
      echo "FAILED: delegate created $d/ in the mount; quarantined in $q/$d"; bad=1
    fi
    mv -T "$PARK/$d" "$d" && check_moved "$PARK/$d" "$d" || { bad=1; echo "FAILED: $d not restored (still in $PARK?)"; }
  done
  git reset -q -- data runs .claude 2>/dev/null
  for d in data runs; do [ -d "$d" ] || { echo "FAILED: $d/ missing after restore"; bad=1; }; done
  git diff --quiet HEAD -- data runs || { echo "FAILED: data/ or runs/ differs from HEAD after restore"; bad=1; }
  if ! git diff --cached --quiet; then echo "FAILED: index not empty after delegation:"; git diff --cached --stat; bad=1; fi
  if [ -f "$SENT" ]; then
    [ "$(sha256sum "$SENT" | cut -c1-64)" = "$SHA0" ] || { echo "FAILED: sentinel sha256 changed"; bad=1; }
  else echo "FAILED: sentinel missing after restore"; bad=1; fi
  [ -n "$override" ] && exit "$override"
  [ $bad -eq 0 ] && { echo "qwen_run: data/ runs/ restored, index empty, sentinel unchanged (delegate exit $rc)"; exit $rc; }
  exit 5
}
trap restore EXIT INT TERM

# ---- park ----
mkdir -p "$PARK"
for d in data runs; do
  mv -T "$d" "$PARK/$d" && check_moved "$d" "$PARK/$d" || { bad=1; break; }
done
if [ $bad -ne 0 ] || [ -e data ] || [ -e runs ]; then
  echo "FAILED: parking incomplete; moving back"; override=3; bad=0; restore
fi
echo "parked data/ runs/ in $PARK"

# ---- delegate (background + wait, so a TERM reaches the trap at once) ----
# QWEN_RUN_DELEGATE (tests of this wrapper only): a script run instead of the real delegate, same arguments
# set -m: the background job gets its own process group (PGID = $child; Git Bash has no setsid), so restore
# can kill the delegate's grandchildren too (kill -- -PGID)
set -m
bash "${QWEN_RUN_DELEGATE:-C:/Users/Palomar/.llama-qwen/qwen-delegate.sh}" --project "$REPO" --plan-file "$BLOCK" &
child=$!; pg=$child
set +m
wait "$child"; rc=$?
child=""
restore
