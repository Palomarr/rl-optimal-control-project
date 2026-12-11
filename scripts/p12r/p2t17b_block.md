# Task: phase 12r Part 2 T17: `scripts/p12r/score_snaps.py`

Create exactly ONE new file: `scripts/p12r/score_snaps.py`. Do not create, edit or delete any other file. Do not
edit `tests/`, `docs/`, `data/`, `runs/`, `.claude/` or any other file in `scripts/`. Do not run pytest; do not
install anything. Keep LF line endings. The red tests are already in the tree
(`tests/test_sm_score_snaps.py`); do not edit them; the reviewer runs them.

**HOW TO WORK.** Write the file below exactly, character for character, with one `write` tool call. Do not
explore the repo, do not "improve", rename, reorder or simplify anything, do not add imports. Then run
`python3 -c "import ast; ast.parse(open('scripts/p12r/score_snaps.py').read())"`, fix only a syntax error if
one is reported, and stop.

## The file `scripts/p12r/score_snaps.py`
```python
"""Phase 12r Part 2 T17: GPU-sim scores for the early actor snapshots of one S run.

    python scripts/p12r/score_snaps.py --run RUN_DIR [--score-pool POOL.pt] [--device cuda]
    python scripts/p12r/score_snaps.py --run RUN_DIR --verify N [--score-pool POOL.pt] [--device cuda]

A run writes `snap-NNNNNN/actor.pt` and nothing else at its early snapshot points. This tool scores each such
actor the way `Runner.save` scores a K1 save (`runner.score_actor`, the challenge config, the run's own dtype
and actor widths, the score pool) and writes `score.json` beside it in the K1 format {gp, outcome, gp_mean}.
A snapshot that already has `score.json` is skipped, so a killed job continues where it stopped.

`--verify N` writes nothing: it scores the first N K1 saves (`ckpt-NNNNNN`) again and compares each result
with the `score.json` the run wrote. Exit code 0 only if at least one save was compared and all are identical.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dreamnav.config import EnvConfig
from dreamnav.gpusim.layout_pool import LayoutPool, build_pool
from dreamnav.supermimic.nets import MultiEncoderAE
from dreamnav.supermimic.runner import score_actor

ENV = EnvConfig(scenario="challenge")  # what Runner uses when no env_config is given
SNAP = re.compile(r"snap-\d{6}")
CKPT = re.compile(r"ckpt-\d{6}")


def dirs(run, pattern):
    """The sub-directories of `run` whose whole name matches `pattern` and that hold actor.pt, in name order."""
    found = [d for d in Path(run).iterdir()
             if d.is_dir() and pattern.fullmatch(d.name) and (d / "actor.pt").is_file()]
    return sorted(found, key=lambda d: d.name)


def run_cfg(run):
    """The run's cfg, from the meta.json of its first K1 save that has one."""
    for d in dirs(run, CKPT):
        meta = d / "meta.json"
        if meta.is_file():
            return json.loads(meta.read_text(encoding="utf-8"))["cfg"]
    raise SystemExit(f"no ckpt-NNNNNN/meta.json under {run}")


def score_dir(d, cfg, pool, config, device):
    """Score the actor saved in directory `d`; returns {gp, outcome, gp_mean}."""
    actor = MultiEncoderAE(hidden=tuple(cfg["actor_hidden"]))
    actor.load_state_dict(torch.load(Path(d) / "actor.pt", map_location="cpu", weights_only=True))
    actor = actor.to(device).eval()
    return score_actor(actor, pool, config, getattr(torch, cfg["dtype"]), torch.device(device))


def score_snaps(run, pool, config=ENV, device="cuda", log=print):
    """Write score.json into every snapshot directory that has none; returns the names scored, in order."""
    cfg = run_cfg(run)
    done = []
    for d in dirs(run, SNAP):
        target = d / "score.json"
        if target.exists():
            continue
        score = score_dir(d, cfg, pool, config, device)
        tmp = d / "score.json.tmp"
        tmp.write_text(json.dumps(score), encoding="utf-8")
        os.replace(tmp, target)
        log(f"SNAP {d.name} gp_mean={score['gp_mean']:.4f}")
        done.append(d.name)
    return done


def verify(run, pool, config=ENV, device="cuda", limit=None, log=print):
    """Score K1 saves again and compare with their stored score.json; writes nothing.

    Only saves that have a score.json count; `limit` = how many of them (None = all). One row per save:
    {label, same (the whole stored dict equals the new one), max_gp_diff (largest per-course gp difference)}.
    """
    cfg = run_cfg(run)
    saves = [d for d in dirs(run, CKPT) if (d / "score.json").is_file()]
    rows = []
    for d in saves[:limit]:
        old = json.loads((d / "score.json").read_text(encoding="utf-8"))
        new = score_dir(d, cfg, pool, config, device)
        diff = max(abs(a - b) for a, b in zip(old["gp"], new["gp"], strict=True))
        rows.append({"label": d.name, "same": old == new, "max_gp_diff": diff})
        log(f"VERIFY {d.name} same={old == new} max_gp_diff={diff:.3g}")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="score the early actor snapshots of one S run (phase 12r Part 2 T17)")
    p.add_argument("--run", required=True, help="the run directory (holds ckpt-NNNNNN and snap-NNNNNN)")
    p.add_argument("--score-pool", default="", help="a saved LayoutPool; default: built from the run's score_ids")
    p.add_argument("--device", default="cuda")
    p.add_argument("--verify", type=int, default=0, metavar="N",
                   help="write nothing; score the first N K1 saves again and compare with their score.json")
    a = p.parse_args(argv)
    cfg = run_cfg(a.run)
    pool = LayoutPool.load(a.score_pool) if a.score_pool else build_pool(list(cfg["score_ids"]))
    if a.verify > 0:
        rows = verify(a.run, pool, ENV, a.device, limit=a.verify)
        same = sum(1 for r in rows if r["same"])
        print(f"VERIFY {same}/{len(rows)} identical")
        return 0 if rows and same == len(rows) else 1
    done = score_snaps(a.run, pool, ENV, a.device)
    print(f"SNAPS scored {len(done)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

## Acceptance (checked by the reviewer, not by you)
- `git status --short` shows exactly one new path, `scripts/p12r/score_snaps.py`.
- The file equals the block above byte for byte (LF line endings, one trailing newline).
- `tests/test_sm_score_snaps.py`: 20 passed.
