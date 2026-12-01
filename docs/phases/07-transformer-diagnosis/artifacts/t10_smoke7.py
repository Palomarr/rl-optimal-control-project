"""T10 live smoke 7: every summary.json present; the 75 layout_ids identical across the 12 flights."""
import csv, json, os, sys
R = "runs/phase07"; names = [f"{a}-seed{s}-B" for a in ("gru", "tf-small", "tf-small-r22", "tf-small-pcal") for s in range(3)]
ids = {}
for n in names:
    assert os.path.exists(f"{R}/{n}/summary.json"), n
    s = json.load(open(f"{R}/{n}/summary.json")); assert s["layout_seed_start"] == 1370000, n
    rows = list(csv.DictReader(open(f"{R}/{n}/episodes.csv")))
    key = "layout_id" if "layout_id" in rows[0] else "layout_seed"
    ids[n] = [r[key] for r in rows]
    st = [r.get("status") or r.get("outcome") for r in rows]
    succ = sum(r["success"] == "True" for r in rows); coll = sum(r.get("collision", r.get("collided", "")) == "True" for r in rows)
    print(f"{n:22s} n={len(rows)} success={succ} collision={coll} timeout={len(rows)-succ-coll}")
ref = ids[names[0]]
ok = len(ref) == 75 and len(set(ref)) == 75 and all(v == ref for v in ids.values())
print("layout ids identical across 12 flights:", ok, f"(key {key}, first {ref[0]}, last {ref[-1]})"); sys.exit(0 if ok else 1)
