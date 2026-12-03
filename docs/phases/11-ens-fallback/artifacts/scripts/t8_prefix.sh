# T8 step 5: FB prefix pairs (+ known-bad: a directory instead of a pairs file must refuse)
S="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11"
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
printf 'runs/phase10/ens-a-B runs/phase11/k0/ens-a-FB\nruns/phase10/ens-c-B runs/phase11/k0/ens-c-FB\n' > /tmp/p11-t8-pairs
bash "$S/prefix_runs.sh" /tmp/p11-t8-pairs; echo "prefix_runs rc=$?"
bash "$S/prefix_runs.sh" runs/phase10/ens-a-B runs/phase11/k0/ens-a-FB > /dev/null 2>&1; echo "known-bad (dir arg) rc=$?"
python3 -c "import json;s=json.load(open('runs/phase11/k0/ens-a-FB/summary.json'));print(list(s)[:30])"
