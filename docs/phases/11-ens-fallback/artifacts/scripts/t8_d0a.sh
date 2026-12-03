# T8 step 3: D0a determinism, phase 11 D0 flight vs phase 10 AND flight (args: pairs new:ref names)
S="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11"
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
for P in "$@"; do
  ~/venvs/dreamnav/bin/python "$S/d0a_check.py" runs/phase11/d0/${P%%:*} runs/phase10/${P#*:}; echo "${P} rc=$?"
done
