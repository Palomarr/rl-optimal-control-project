# Task: phase 12r Part 2 T1 — create `dreamnav/supermimic/` with `normalization.py` (empirical normalisation)

Create exactly TWO new files: `dreamnav/supermimic/__init__.py` and `dreamnav/supermimic/normalization.py`.
Do not create, edit or delete any other file. Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`,
`.claude/`. Do not run pytest; do not install anything. Use LF line endings.

The red test file is `tests/test_sm_normalization.py` (already in the tree; do not edit it). It must pass
(6 tests); the reviewer runs it.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add imports. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/supermimic/__init__.py` with the one line below.
2. Your SECOND tool call is the `write` that creates `dreamnav/supermimic/normalization.py` with the code below.
3. Then run `python3 -c "import ast; ast.parse(open('dreamnav/supermimic/normalization.py').read())"`, fix
   only a syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- `forward` never updates the statistics and never clips. The divisor is `sqrt(var) + eps`, NOT `sqrt(var + eps)`.
- `update` does nothing unless the module is in training mode (`self.training`).
- The variance line uses the UPDATED mean (`self.mean` after `mean += rate * delta`), and the batch variance is
  the biased one (`unbiased=False`).
- `mean`, `var`, `count` are registered buffers (all three appear in `state_dict()`); `count` is float64.
- `eps` default is `1e-2`.

## File 1: `dreamnav/supermimic/__init__.py` (exactly this one line)
```python
"""SuperMimic reproduction on the GPU simulator (phase 12r Part 2)."""
```

## File 2: `dreamnav/supermimic/normalization.py` (exactly this, the whole file)
```python
"""Empirical (running mean/variance) normalisation for the SuperMimic reproduction (phase 12r Part 2 T1)."""

import torch


class EmpiricalNormalization(torch.nn.Module):
    """Normalise with running statistics that change only through `update` in training mode (spec W2)."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    def forward(self, x):
        return (x - self.mean) / (torch.sqrt(self.var) + self.eps)

    @torch.no_grad()
    def update(self, x):
        if not self.training:
            return
        n = x.shape[0]
        self.count += n
        rate = float(n / self.count.item())
        bm = x.mean(0)
        bv = x.var(0, unbiased=False)
        delta = bm - self.mean
        self.mean += rate * delta
        self.var += rate * (bv - self.var + delta * (bm - self.mean))
```
