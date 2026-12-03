# T8 steps 4-5: d0_read (real mode) + FB prefix checks + FB picks on phase 10 AND-lock courses
S="/mnt/c/Users/Palomar/Desktop/RL&OC/Project/_scripts/p11"
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
PYTHONPATH=. ~/venvs/dreamnav/bin/python "$S/d0_read.py"; echo "d0_read rc=$?"
for e in a c; do bash "$S/prefix_runs.sh" runs/phase10/ens-$e-B runs/phase11/k0/ens-$e-FB | tail -1; echo "prefix ens-$e rc=${PIPESTATUS[0]}"; done
~/venvs/dreamnav/bin/python - <<'PY'
import csv, json
for e in "ac":
    ref = {r["layout_id"]: r for r in csv.DictReader(open(f"runs/phase10/ens-{e}-B/episodes.csv"))}
    fb = {r["layout_id"]: r for r in csv.DictReader(open(f"runs/phase11/k0/ens-{e}-FB/episodes.csv"))}
    lock = [k for k, r in ref.items() if r["timeout"] == "True" and int(r["fallbacks_no_valid"]) >= 100]
    hit = [k for k in lock if int(fb[k]["best_mean_picks"]) > 0]
    s = json.load(open(f"runs/phase11/k0/ens-{e}-FB/summary.json"))
    keys = [k for k in s if any(w in k for w in ("success", "collision", "timeout", "fallback", "best_mean"))]
    print(f"ens-{e}-FB lock courses {len(lock)}, with >=1 pick {len(hit)}; " + ", ".join(f"{k}={s[k]}" for k in keys if not isinstance(s[k], (dict, list))))
PY
