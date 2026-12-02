"""Write a copy of a world.pt with every floating weight set to NaN (T7 known-bad)."""
import sys
import torch
src, dst = sys.argv[1:3]
ckpt = torch.load(src, weights_only=True, map_location="cpu")
n = 0
for key, value in ckpt.items():
    if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
        for name, tensor in value.items():
            if tensor.is_floating_point():
                tensor.fill_(float("nan")); n += 1
print(f"nan tensors={n}")
assert n > 0
torch.save(ckpt, dst)
