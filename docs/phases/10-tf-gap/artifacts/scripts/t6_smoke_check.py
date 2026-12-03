"""t6_smoke_check.py FLIGHT_DIR WORLD: 5 rows on 1950000-1950004, one checkpoint_sha256 = sha256(WORLD)."""
import csv, hashlib, json, sys
from pathlib import Path
d, w = Path(sys.argv[1]), sys.argv[2]
rows = list(csv.DictReader(open(d / "episodes.csv", newline="")))
s = json.load(open(d / "summary.json"))
ids = sorted(int(r["layout_id"]) for r in rows)
digest = hashlib.sha256(Path(w).read_bytes()).hexdigest()
fails = []
if ids != list(range(1950000, 1950005)): fails.append(f"layout ids {ids}")
if list(s["checkpoint_sha256"].values()) != [digest]: fails.append(f"checkpoint_sha256 {s['checkpoint_sha256']} != {digest[:12]}")
for r in rows:
    print("ep", {k: r[k] for k in r if k in ("layout_id", "success", "collision", "timeout", "latency_mean_ms", "latency_p95_ms")})
print("FAIL: " + "; ".join(fails) if fails else f"T6 smoke: pass ({len(rows)} rows, sha {digest[:12]})")
sys.exit(1 if fails else 0)
