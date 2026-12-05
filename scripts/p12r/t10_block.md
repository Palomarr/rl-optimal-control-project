# Task: phase 12r T10 — create `dreamnav/gpusim/spans.py` and `dreamnav/gpusim/layout_pool.py`

Create exactly TWO new files: `dreamnav/gpusim/spans.py` and `dreamnav/gpusim/layout_pool.py`. Do not create,
edit or delete any other file. Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`, `.claude/`,
`dreamnav/gpusim/__init__.py`. Do not run pytest (pybullet is not installed in your sandbox); do not install
anything. Use LF line endings.

The red test file is `tests/test_gpusim_layout_pool.py` (already in the tree; do not edit it). It must pass
(4 tests); the reviewer runs it.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add imports. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/gpusim/spans.py` with the first code block.
2. Your SECOND tool call is the `write` that creates `dreamnav/gpusim/layout_pool.py` with the second block.
3. Then run `python3 -c "import ast; [ast.parse(open(f).read()) for f in ('dreamnav/gpusim/spans.py', 'dreamnav/gpusim/layout_pool.py')]"`,
   fix only a syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- Spans are half-open `(lo, hi)` tuples of train layout ids.
- Box order per row: the 6 room boxes from `geometry.room_boxes` first, then `layout["boxes"]` in order;
  unused slots up to 16 are zero and masked False. More than 16 boxes raises `ValueError`.
- Paths are padded by repeating each path's last point (`pad_paths` semantics), never with zeros.
- `_one` is a top-level function so `multiprocessing.Pool` can pickle it.

## Code 1 (exactly this, the whole file `dreamnav/gpusim/spans.py`)
```python
"""Layout-id spans of phase 12r (half-open train ids; registered in data/planned-ranges.json)."""

POOL_SPAN = (600000, 620000)
GATE_SPAN = (700000, 700200)
PILOT_SPAN = (700200, 700300)
GATE3_SPAN = (700300, 700500)  # rev 3: the Gate 3 PathPilot course set, never used elsewhere
FIXTURE_SPAN = (700500, 700511)
ROUTE_GOLDEN_ID = 900501
```

## Code 2 (exactly this, the whole file `dreamnav/gpusim/layout_pool.py`)
```python
"""A pool of challenge layouts as padded CPU float64 tensors for the GPU sim (phase 12r T10)."""
from dataclasses import dataclass, fields
from multiprocessing import Pool
from typing import Sequence

import numpy as np
import torch

from dreamnav.gpusim.geometry import room_boxes
from dreamnav.gpusim.subgoal import pad_paths
from dreamnav.layouts import challenge_layout

MAX_BOXES = 16


@dataclass
class LayoutPool:
    ids: torch.Tensor
    W: torch.Tensor
    start: torch.Tensor
    goals: torch.Tensor
    box_c: torch.Tensor
    box_h: torch.Tensor
    box_mask: torch.Tensor
    paths: torch.Tensor
    path_len: torch.Tensor

    def to(self, device):
        return LayoutPool(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def save(self, path):
        torch.save({f.name: getattr(self, f.name) for f in fields(self)}, path)

    @classmethod
    def load(cls, path):
        return cls(**torch.load(path, weights_only=True))


def _one(layout_id):
    layout = challenge_layout(int(layout_id))
    W = float(layout["room"][1])
    rc, rh = room_boxes(torch.tensor([W], dtype=torch.float64))
    centers = [rc[0].numpy()] + [np.asarray(c, dtype=np.float64).reshape(1, 3) for c, _ in layout["boxes"]]
    halves = [rh[0].numpy()] + [np.asarray(h, dtype=np.float64).reshape(1, 3) for _, h in layout["boxes"]]
    box_c = np.concatenate(centers, axis=0)
    box_h = np.concatenate(halves, axis=0)
    if box_c.shape[0] > MAX_BOXES:
        raise ValueError(f"layout {layout_id} needs {box_c.shape[0]} boxes > {MAX_BOXES}")
    paths = [np.asarray(p, dtype=np.float64)[:, :2] for p in layout["paths"]]
    return (int(layout_id), W, np.asarray(layout["start"], dtype=np.float64),
            np.asarray(layout["goals"], dtype=np.float64), box_c, box_h, paths)


def build_pool(ids: Sequence[int], workers: int = 8) -> LayoutPool:
    with Pool(workers) as pool:
        rows = pool.map(_one, list(ids), chunksize=64)
    P = len(rows)
    box_c = np.zeros((P, MAX_BOXES, 3), dtype=np.float64)
    box_h = np.zeros((P, MAX_BOXES, 3), dtype=np.float64)
    box_mask = np.zeros((P, MAX_BOXES), dtype=bool)
    for i, row in enumerate(rows):
        n = row[4].shape[0]
        box_c[i, :n] = row[4]
        box_h[i, :n] = row[5]
        box_mask[i, :n] = True
    padded, lengths = pad_paths([p for row in rows for p in row[6]])
    return LayoutPool(
        ids=torch.tensor([row[0] for row in rows], dtype=torch.int64),
        W=torch.tensor([row[1] for row in rows], dtype=torch.float64),
        start=torch.from_numpy(np.stack([row[2] for row in rows])),
        goals=torch.from_numpy(np.stack([row[3] for row in rows])),
        box_c=torch.from_numpy(box_c),
        box_h=torch.from_numpy(box_h),
        box_mask=torch.from_numpy(box_mask),
        paths=torch.from_numpy(padded).reshape(P, 3, padded.shape[1], 2),
        path_len=torch.from_numpy(lengths).reshape(P, 3),
    )
```
