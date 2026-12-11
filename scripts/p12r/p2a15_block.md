# Task: phase 12r Part 2, spec A15: step-1 counters in `dreamnav/supermimic/runner.py`

Edit exactly ONE file: `dreamnav/supermimic/runner.py`. Do not create, edit or delete any other file. Do not
edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`, `.claude/`. Do not run pytest; do not install anything.
Keep LF line endings. The red test is `tests/test_sm_runner.py::test_step1_shares_counted` (already in the
tree; do not edit it); the reviewer runs it.

**HOW TO WORK.** Make the five edits below exactly, character for character, each with one `edit` tool call.
Do not explore the repo, do not "improve", rename, reorder or simplify anything, do not add imports. Then run
`python3 -c "import ast; ast.parse(open('dreamnav/supermimic/runner.py').read())"`, fix only a syntax error
if one is reported, and stop.

## Edit 1: the STATS tuple
Replace the line
```python
STATS = ("episodes", "successes", "collisions", "timeouts")
```
with
```python
STATS = ("episodes", "successes", "collisions", "timeouts", "sampler_starts", "step1_successes", "step1_bonuses")
```

## Edit 2: in `Runner.__init__`
Replace
```python
        self.stats = dict.fromkeys(STATS, 0)
        self.reward_mean = 0.0
```
with
```python
        self.stats = dict.fromkeys(STATS, 0)
        self.reward_mean = 0.0
        # rows whose episode began with a sampler draw and that have not stepped yet (spec A15)
        self.fresh = torch.zeros(cfg.n_envs, dtype=torch.bool, device=dev)
```

## Edit 3: in `Runner.collect`
Replace
```python
            self._last = (reward.mean(), (terminated | truncated).sum(), info["success"].sum(),
                          info["collision"].sum(), truncated.sum())
```
with
```python
            done, fresh = terminated | truncated, self.fresh
            self._last = (reward.mean(), done.sum(), info["success"].sum(), info["collision"].sum(),
                          truncated.sum(), fresh.sum(), (fresh & info["success"]).sum(),
                          (fresh & info["reached"]).sum())
            self.fresh = done.clone()
```

## Edit 4: in the resume-state dict of `Runner.save`
Replace
```python
            "stats": self.stats, "reward_mean": self.reward_mean,
```
with
```python
            "stats": self.stats, "reward_mean": self.reward_mean, "fresh": self.fresh.clone(),
```

## Edit 5: in the resume loader
Replace
```python
        self.stats, self.reward_mean = dict(state["stats"]), float(state["reward_mean"])
```
with
```python
        self.stats, self.reward_mean = dict(state["stats"]), float(state["reward_mean"])
        self.fresh = state["fresh"].to(self.device).clone()
```

## Rules the code must keep
- `fresh` used for the counts is the value from BEFORE this step; `self.fresh` is set to this step's `done`
  only after `self._last` is built.
- The order of the last three entries of `self._last` matches the last three names in `STATS`.
