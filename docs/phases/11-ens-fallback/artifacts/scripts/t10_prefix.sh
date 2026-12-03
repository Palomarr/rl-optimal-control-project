# T10 (rev 2, A7): fresh AND vs KSEL prefix pairs for each flown ensemble pair (gru-ens pair only if flown).
S="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11"
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
: > /tmp/p11-t10-pairs
for E in ens-a ens-c gru-ens; do
  [ -f runs/phase11/$E-AND/summary.json ] && [ -f runs/phase11/$E-KSEL/summary.json ] && echo "runs/phase11/$E-AND runs/phase11/$E-KSEL" >> /tmp/p11-t10-pairs
done
bash "$S/prefix_runs.sh" /tmp/p11-t10-pairs; echo "prefix_runs rc=$?"
