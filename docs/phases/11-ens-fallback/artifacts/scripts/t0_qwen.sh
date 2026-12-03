#!/usr/bin/env bash
# T0 step 3 (Git Bash, via run_in_background): qwen_run.sh and unpark.sh known-goods / known-bads with fake delegates.
# Leaves the repo as found: README.md (touched by fake/bad.sh) is restored from HEAD only if it was clean before;
# the quarantine dir bad_runs.sh produces is removed after it is recorded.
set -u
P="C:/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11"
REPO="C:/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
PARK="C:/Users/Palomar/p11-parked"
SENT="runs/phase10/ens/E-a/ensemble.json"
cd "$REPO" || exit 1
sha() { sha256sum "$SENT" | cut -c1-64; }
state() { echo "  dirs: data=$([ -d data ] && echo y || echo n) runs=$([ -d runs ] && echo y || echo n) parked=$(ls -A "$PARK" | tr '\n' ' ') sentinel_same=$([ "$(sha)" = "$SHA0" ] && echo y || echo n) index_empty=$(git diff --cached --quiet && echo y || echo n)"; }
git diff --quiet -- README.md || { echo "README.md dirty before the test; refusing"; exit 1; }
SHA0=$(sha); echo "sentinel sha256 $SHA0"; cp README.md /tmp/p11-readme.bak
run() { QWEN_RUN_DELEGATE="$P/fake/$1" bash "$P/qwen_run.sh" "$P/fake/block.md" > /tmp/p11-qr-$1.out 2>&1; echo $?; }

echo "== good.sh (want 0)"; rc=$(run good.sh); echo "  rc=$rc; $(tail -1 /tmp/p11-qr-good.sh.out)"; state
echo "== bad.sh (want 5 naming README.md)"; rc=$(run bad.sh); echo "  rc=$rc; $(grep -o 'README.md[^|]*' /tmp/p11-qr-bad.sh.out | head -1)"
git reset -q -- README.md; cp /tmp/p11-readme.bak README.md; git diff --quiet -- README.md && echo "  README.md restored byte-exact"; state
echo "== bad_runs.sh (want 5, quarantine)"; rc=$(run bad_runs.sh); echo "  rc=$rc; $(grep -m1 quarantined /tmp/p11-qr-bad_runs.sh.out)"
q=$(ls -d "$PARK"/created-* 2>/dev/null); [ -n "$q" ] && [ -f "$q/runs/evil.txt" ] && echo "  quarantine holds runs/evil.txt; removing $q" && rm -rf "$q"; state
echo "== WSL dreamnav probe running (want 3, nothing moved)"
wsl -d Ubuntu -- bash -c "exec -a dreamnav-probe sleep 40" & probe=$!; sleep 5
rc=$(run good.sh); echo "  rc=$rc; $(tail -1 /tmp/p11-qr-good.sh.out)"; state
kill $probe 2>/dev/null; wsl -d Ubuntu -- pkill -f dreamnav-probe; wait $probe 2>/dev/null
echo "== TERM after parking (want restore, 143)"
QWEN_RUN_DELEGATE="$P/fake/slow.sh" bash "$P/qwen_run.sh" "$P/fake/block.md" > /tmp/p11-qr-term.out 2>&1 & qr=$!
for i in $(seq 1 30); do [ -e "$PARK/runs" ] && break; sleep 1; done
echo "  parked after ${i}s: $(ls -A "$PARK" | tr '\n' ' ')"; kill -TERM $qr; wait $qr; echo "  rc=$?; $(tail -1 /tmp/p11-qr-term.out)"; state
echo "== unpark.sh nothing parked (want 0)"; bash "$P/unpark.sh" > /tmp/p11-up.out 2>&1; echo "  rc=$?; $(tail -1 /tmp/p11-up.out)"
echo "== unpark.sh runs parked (want 0, restored)"; mv -T runs "$PARK/runs"; bash "$P/unpark.sh" > /tmp/p11-up.out 2>&1; echo "  rc=$?; $(grep -m1 unparked /tmp/p11-up.out); $(tail -1 /tmp/p11-up.out)"; state
echo "== unpark.sh parked AND present (want 4)"; mkdir "$PARK/data"; bash "$P/unpark.sh" > /tmp/p11-up.out 2>&1; echo "  rc=$?; $(tail -1 /tmp/p11-up.out)"; rmdir "$PARK/data"; state
git status --short
