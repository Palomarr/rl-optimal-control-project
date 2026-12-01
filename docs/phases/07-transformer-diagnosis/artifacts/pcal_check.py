"""T9 live smoke 5: (a, b) of a world-pcal.pt equal stage O's subgoal planner fit to 1e-9; print against phase 06 world-cal."""
import json, math, sys
import torch
pcal, stage_o, cal6 = sys.argv[1:4]
c = torch.load(pcal, weights_only=True, map_location="cpu")
o = json.load(open(stage_o))["platt"]["planner"]
k = torch.load(cal6, weights_only=True, map_location="cpu")
a, b = float(c["collision_a"]), float(c["collision_b"])
ok = a > 0 and abs(a - o["a"]) <= 1e-9 and abs(b - o["b"]) <= 1e-9 and c["calibration"].get("regime") == "planner"
print(f"pcal a={a:.6f} b={b:.6f} thr={c['risk_threshold']:.4f} | stage O a={o['a']:.6f} b={o['b']:.6f} "
      f"| |da|={abs(a-o['a']):.2e} |db|={abs(b-o['b']):.2e} | p06 cal a={float(k['collision_a']):.6f} b={float(k['collision_b']):.6f} "
      f"thr={k['risk_threshold']:.4f} | n={c['calibration']['transitions']} pos={c['calibration']['positives']} -> {'MATCH' if ok else 'MISMATCH'}")
sys.exit(0 if ok else 1)
