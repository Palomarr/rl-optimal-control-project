"""t7_smoke_sum.py DIR...: per flight S/C/T counts, mean latency, members, risk_threshold."""
import csv, json, sys
for d in sys.argv[1:]:
    rows = list(csv.DictReader(open(f"{d}/episodes.csv"))); mp = json.load(open(f"{d}/summary.json"))["mpc_planner"]
    c = lambda k: sum(r[k] == "True" for r in rows)
    lat = sum(float(r["latency_mean_ms"]) for r in rows) / len(rows)
    print(f"{d.split('/')[-1]}: S/C/T {c('success')}/{c('collision')}/{c('timeout')} lat {lat:.1f} ms thr {mp['risk_threshold']:.4f} members {[m.split('/')[-3] + '/' + m.split('/')[-2] for m in mp['members']]}")
