# T8 step 5: FB S/C/T + fallback counters vs phase 10 AND, from episodes.csv
cd "/mnt/c/Users/Palomar/Desktop/RL&OC/Project/rl-optimal-control-project"
python3 - <<'PY'
import csv
def tally(p):
    rows = list(csv.DictReader(open(p)))
    t = lambda k: sum(r[k] == "True" for r in rows)
    n = lambda k: sum(int(float(r[k])) for r in rows) if k in rows[0] else "n/a"
    return f"S/C/T {t('success')}/{t('collision')}/{t('timeout')} of {len(rows)}; no_valid {n('fallbacks_no_valid')}, risk {n('fallbacks_risk')}, best_mean_picks {n('best_mean_picks')}"
for e in "ac":
    print(f"ens-{e}-B  (p10 AND):", tally(f"runs/phase10/ens-{e}-B/episodes.csv"))
    print(f"ens-{e}-FB (p11):    ", tally(f"runs/phase11/k0/ens-{e}-FB/episodes.csv"))
PY
