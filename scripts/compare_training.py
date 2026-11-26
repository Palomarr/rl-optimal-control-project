"""Compare two train-world outputs: loss histories and every model tensor must be identical."""

import json
import sys
from pathlib import Path

import torch


def compare(golden, new):
    golden, new = Path(golden), Path(new)
    histories = [json.loads((path / "training.json").read_text())["history"] for path in (golden, new)]
    if len(histories[0]) != len(histories[1]):
        return f"history length differs: {len(histories[0])} vs {len(histories[1])}"
    for left, right in zip(*histories):
        for key in ["epoch", "train_loss", "val_loss"]:
            if key not in left or key not in right:
                return f"history row {left.get('epoch')}: key {key} missing"
            if left[key] != right[key]:
                return f"epoch {left['epoch']}: {key} differs: {left[key]!r} vs {right[key]!r}"
    models = [torch.load(path / "world.pt", weights_only=True)["model"] for path in (golden, new)]
    if set(models[0]) != set(models[1]):
        return f"model keys differ: {sorted(set(models[0]) ^ set(models[1]))}"
    for key, value in models[0].items():
        if not torch.equal(value, models[1][key]):
            return f"model tensor {key} differs"
    return None


def main():
    if len(sys.argv) != 3:
        print("usage: compare_training.py GOLDEN_DIR NEW_DIR")
        return 2
    difference = compare(sys.argv[1], sys.argv[2])
    if difference:
        print(f"DIFFERENT: {difference}")
        return 1
    print(f"identical: {sys.argv[1]} == {sys.argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
