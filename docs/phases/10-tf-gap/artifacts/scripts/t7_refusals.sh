# T7 fly.sh refusal known-bads (SMOKE=1): existing output -> 3, dirty scripts/ -> 5, fake PRED -> 6. Nothing flies.
S='/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p10'
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
SMOKE=1 bash $S/fly.sh ens-a-B > /dev/null; echo "existing output rc=$?"
P=scripts/_p10_dirty_probe.txt; test ! -e $P && echo probe > $P
SMOKE=1 bash $S/fly.sh tf-small-seed1-B > /dev/null; echo "dirty scripts rc=$?"; rm -f $P
SMOKE=1 P10_KGB=1 P10_FAKE_PRED=d74f030 bash $S/fly.sh tf-small-seed1-B > /dev/null; echo "fake PRED rc=$?"
test ! -e ~/p10-smoke/fly/tf-small-seed1-B && echo "no tf-small-seed1-B output written"
git status --porcelain -- scripts dreamnav | wc -l
