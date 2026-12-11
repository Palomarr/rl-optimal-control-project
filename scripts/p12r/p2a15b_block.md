# Task: phase 12r Part 2, spec A15 fix: the reset sampler redraws starts inside a goal radius

Edit exactly THREE files: `dreamnav/supermimic/reset_sampler.py`, `dreamnav/supermimic/runner.py`,
`dreamnav/supermimic/ppo_gpu.py`. Do not create, edit or delete any other file. Do not edit `tests/`, `docs/`,
`data/`, `runs/`, `scripts/`, `.claude/`. Do not run pytest; do not install anything. Keep LF line endings.
The red tests are already in the tree (`tests/test_sm_reset_sampler.py`, `tests/test_sm_runner.py`,
`tests/test_sm_ppo_gpu.py`); do not edit them; the reviewer runs them.

**HOW TO WORK.** Make the six edits below exactly, character for character, each with one `edit` tool call.
Do not explore the repo, do not "improve", rename, reorder or simplify anything, do not add imports. Then run
`python3 -c "import ast; [ast.parse(open('dreamnav/supermimic/'+f).read()) for f in ('reset_sampler.py','runner.py','ppo_gpu.py')]"`,
fix only a syntax error if one is reported, and stop.

## Edit 1 (`reset_sampler.py`): a new module constant
Replace the line
```python
BIN_LEN = 0.8        # m of route arc = 1 s at EnvConfig.max_speed_xy
```
with
```python
BIN_LEN = 0.8        # m of route arc = 1 s at EnvConfig.max_speed_xy
REDRAW_LIMIT = 1000  # draw rounds before giving up (spec A15)
```

## Edit 2 (`reset_sampler.py`): `ReturnSampler.__init__` signature
Replace the line
```python
                 explore=0.5, keep=0.1, device="cpu", seed=0):
```
with
```python
                 explore=0.5, keep=0.1, device="cpu", seed=0, goal_radius=0.3):
```

## Edit 3 (`reset_sampler.py`): in `ReturnSampler.__init__`
Replace the line
```python
        self.start = pool.start.to(self.device)
```
with
```python
        self.start = pool.start.to(self.device)
        self.goals = pool.goals.to(self.device, torch.float64)
        self.goal_radius = float(goal_radius)
```

## Edit 4 (`reset_sampler.py`): the whole `draw` method
Replace
```python
    def draw(self, mask, layout_index) -> dict:
        """Full-N start overrides; the caller applies only the rows in mask."""
        layout = layout_index.to(self.device)
        p = self.probs[None] * self.valid[layout]
        p = p / p.sum(1, keepdim=True)
        bin = torch.multinomial(p.cpu(), 1, generator=self.generator).squeeze(1).to(self.device)
        u = torch.rand(self.n, generator=self.generator, dtype=torch.float64).to(self.device)
        leg_len = self.leg_len[layout]
        arc_total = torch.minimum((bin + u) * BIN_LEN, self.route_len[layout] - 1e-3)
        leg = (leg_len.cumsum(1) <= arc_total[:, None]).sum(1).clamp(max=2)
        arc = arc_total - _leg_begin(leg_len, leg)
        xy = point_at_arc(self.paths[layout, leg], self.path_len[layout, leg], arc)
        start = self.start[layout]
        pos = torch.cat([xy.to(start.dtype), start[:, 2:3]], dim=1)
        return {"pos": pos, "goal_index": leg, "tracker_arc": arc.to(torch.float64)}
```
with
```python
    def draw(self, mask, layout_index) -> dict:
        """Full-N start overrides; the caller applies only the rows in mask.

        Spec A15: a row in mask is drawn again (bin and position) until its start is neither within goal_radius
        of its leg's goal nor past the route's end. Rows outside mask keep their first draw, valid or not.
        """
        layout = layout_index.to(self.device)
        need = mask.to(self.device).bool().clone()
        p = self.probs[None] * self.valid[layout]
        p = p / p.sum(1, keepdim=True)
        leg_len = self.leg_len[layout]
        route_len = self.route_len[layout]
        start = self.start[layout]
        out = None
        for _ in range(REDRAW_LIMIT):
            bin = torch.multinomial(p.cpu(), 1, generator=self.generator).squeeze(1).to(self.device)
            u = torch.rand(self.n, generator=self.generator, dtype=torch.float64).to(self.device)
            raw = (bin + u) * BIN_LEN
            arc_total = torch.minimum(raw, route_len - 1e-3)
            leg = (leg_len.cumsum(1) <= arc_total[:, None]).sum(1).clamp(max=2)
            arc = arc_total - _leg_begin(leg_len, leg)
            xy = point_at_arc(self.paths[layout, leg], self.path_len[layout, leg], arc)
            pos = torch.cat([xy.to(start.dtype), start[:, 2:3]], dim=1)
            new = {"pos": pos, "goal_index": leg, "tracker_arc": arc.to(torch.float64)}
            if out is None:
                out = new
            else:
                out = {"pos": torch.where(need[:, None], new["pos"], out["pos"]),
                       "goal_index": torch.where(need, new["goal_index"], out["goal_index"]),
                       "tracker_arc": torch.where(need, new["tracker_arc"], out["tracker_arc"])}
            gap = (pos.to(torch.float64) - self.goals[layout, leg]).norm(dim=-1)
            need = need & ((gap <= self.goal_radius) | (raw >= route_len))
            if not bool(need.any()):
                return out
        raise RuntimeError(f"reset sampler: no valid start after {REDRAW_LIMIT} draws for {int(need.sum())} rows")
```

## Edit 5 (`runner.py`)
Replace the line
```python
        self.sampler = ReturnSampler(pool, cfg.n_envs, device=dev, seed=seed + 2)
```
with
```python
        self.sampler = ReturnSampler(pool, cfg.n_envs, device=dev, seed=seed + 2,
                                     goal_radius=self.env_config.goal_radius)
```

## Edit 6 (`ppo_gpu.py`)
Replace the line
```python
    sim.reset_sampler = ReturnSampler(pool, n_envs, seed=seed + 2, device=device)
```
with
```python
    sim.reset_sampler = ReturnSampler(pool, n_envs, seed=seed + 2, device=device, goal_radius=config.goal_radius)
```

## Rules the code must keep
- Each round draws in this order: one `torch.multinomial`, then one `torch.rand`, both with `self.generator`.
- A row is replaced by the new draw only when it is in `need`; `need` shrinks with `need & (...)`, it never grows.
- The rejection test is `(gap <= self.goal_radius) | (raw >= route_len)` where `raw` is the UNCLAMPED arc.
- After `REDRAW_LIMIT` rounds with rows still in `need`, raise `RuntimeError` whose text contains `no valid start`.
