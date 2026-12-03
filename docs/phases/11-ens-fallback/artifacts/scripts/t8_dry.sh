cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
S="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11"
for n in $(tr -d '\r' < "$S/t8_names.txt"); do echo "$n: $(DRY=1 bash "$S/fly.sh" $n; echo rc=$?)"; done
ls runs/phase11 2>&1; tail -3 ~/p11-logs/batch.out 2>/dev/null
