"""Known-bad helper: flip the first success True -> False in DIR/episodes.csv (scratch copies only)."""
import csv
import sys

p = f"{sys.argv[1]}/episodes.csv"
rows = list(csv.DictReader(open(p, newline="")))
i = next(i for i, r in enumerate(rows) if r["success"] == "True")
rows[i]["success"] = "False"
w = csv.DictWriter(open(p, "w", newline=""), fieldnames=list(rows[0]))
w.writeheader()
w.writerows(rows)
