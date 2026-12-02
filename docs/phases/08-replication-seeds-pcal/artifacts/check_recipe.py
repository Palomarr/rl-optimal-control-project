"""Compare a new training.json's recipe keys with a reference (phase 08 T7)."""
import json
import sys

FIXED = ["architecture", "data_sources", "val_sources", "train_transitions", "lead_steps",
         "model_config", "patience", "positive_weight", "lead_positive_weight",
         "rollout_training_steps", "sequence_length"]
MISSING = None  # a key absent from an older training.json equals null (phase 06 has no rollout_burn)

new = json.load(open(sys.argv[1]))
ref = json.load(open(sys.argv[2]))
keys = FIXED + sorted(k for k in set(new) | set(ref) if "rollout" in k and k not in FIXED)
print("compared:", " ".join(keys))
bad = [k for k in keys if new.get(k, MISSING) != ref.get(k, MISSING)]
for k in bad:
    print(f"DIFF {k}: new={new.get(k, '<missing>')!r} ref={ref.get(k, '<missing>')!r}")
stop_ok = new["stopped_epoch"] == new["best_epoch"] + new["patience"] or new["stopped_epoch"] == 100
print(f"stopped_epoch={new['stopped_epoch']} best_epoch={new['best_epoch']} patience={new['patience']} ok={stop_ok}")
if bad or not stop_ok:
    sys.exit(1)
print("recipe OK")
