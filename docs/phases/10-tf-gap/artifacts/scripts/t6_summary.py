"""t6_summary.py training.json calibrate.log: best_val_loss, epochs, seed, output."""
import json, re, sys
j = json.load(open(sys.argv[1]))
m = re.search(r'"risk_threshold": ([0-9.e-]+)', open(sys.argv[2]).read())
print(f"  seed={j['seed']} best_val_loss={j['best_val_loss']:.5f} best_epoch={j['best_epoch']} stopped_epoch={j['stopped_epoch']} cal_risk_threshold={m.group(1) if m else None}")
