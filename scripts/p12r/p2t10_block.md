# Task: phase 12r Part 2 T10 — create `ratio.py` and `reset_sampler.py`, add the reset hook to `sim.py`

Create exactly TWO new files: `dreamnav/supermimic/ratio.py` and `dreamnav/supermimic/reset_sampler.py`.
Edit exactly ONE existing file: `dreamnav/gpusim/sim.py` (three small replacements, given below).
Do not create, edit or delete any other file. Do not edit `tests/`, `docs/`, `data/`, `runs/`, `scripts/`,
`.claude/`, or any other existing file under `dreamnav/`. Do not run pytest; do not install anything. Use LF line endings.

The red test files are `tests/test_sm_ratio.py` (6 tests), `tests/test_sm_reset_sampler.py` (19 tests) and
`tests/test_sm_sim_hook.py` (5 tests), already in the tree; do not edit them or `tests/golden/`. They must
pass; the reviewer runs them.

**HOW TO WORK.** Transcribe the code below exactly, character for character. Do not explore the repo, do not
"improve", rename, reorder or simplify anything, do not add imports. Keep your thinking before the first
write under ~1000 tokens.
1. Your FIRST tool call is the `write` that creates `dreamnav/supermimic/ratio.py` with FILE 1 below.
2. Your SECOND tool call is the `write` that creates `dreamnav/supermimic/reset_sampler.py` with FILE 2 below.
3. Then make the three replacements in `dreamnav/gpusim/sim.py` with the `edit` tool, one call each. Each OLD
   text occurs exactly once in the file. Change nothing else in that file: no reformatting, no other lines.
4. Then run
   `python3 -c "import ast; [ast.parse(open(p).read()) for p in ('dreamnav/supermimic/ratio.py', 'dreamnav/supermimic/reset_sampler.py', 'dreamnav/gpusim/sim.py')]"`,
   fix only a syntax error if one is reported, and stop.

## Rules the code already follows (do not break them)
- `Ratio.__call__`: the first call stores `step` and returns 1; later calls return
  `int((step - self.prev) * self.ratio)` and advance `self.prev` by `repeats / self.ratio` (NOT `self.prev = step`).
- Sampler tensors `value`, `count`, `effort`, `probs`, `ring_reward` are float64. `record` clamps the bin to
  `[0, n_bins - 1]` and stores `truncated & ~success` as timed-out.
- `_returns`: a success step bootstraps from `self.value.mean()`, a collision from 0, a timeout from its OWN
  bin's value (not the next column's); all three end the episode (`done`).
- `_update`: one sample per (env, episode, bin) = the MEAN of that key's returns; then
  `count = count.clamp(max=memory) + new` and the running-mean update only where `new > 0`.
- `_distribution`: `self.effort += focus.square()` accumulates (never reset).
- `draw` ignores `mask`, draws all N rows with the CPU generator, masks `probs` by `self.valid[layout]`, and
  clamps the route arc to `route_len - 1e-3`.
- `sim.py`: the override block is INSIDE `reset_rows`, inside the `with gpusim_precision():` block, after the
  `self.tracker_arc = ...` line; every override uses `torch.where(m...)`. `reset()` is NOT changed and never
  consults the sampler. Only `step` calls `self.reset_sampler.draw`.

## FILE 1: `dreamnav/supermimic/ratio.py`

```python
"""Update-to-data ratio (upstream runners/supermimic_runner.py:205-221), phase 12r Part 2 T10."""


class Ratio:
    def __init__(self, ratio: float = 4096 / 10 / 2048 / 8 * 16):
        self.ratio = ratio
        self.prev = None

    def __call__(self, step: int) -> int:
        step = int(step)
        if self.prev is None:
            self.prev = step
            return 1
        repeats = int((step - self.prev) * self.ratio)
        self.prev += repeats / self.ratio
        return repeats

    def state_dict(self) -> dict:
        return {"ratio": self.ratio, "prev": self.prev}

    def load_state_dict(self, d: dict) -> None:
        self.ratio = d["ratio"]
        self.prev = d["prev"]
```

## FILE 2: `dreamnav/supermimic/reset_sampler.py`

```python
"""Return-based reset sampler over route-arc bins (upstream runners/reset_sampling.py), phase 12r Part 2 T10."""
import torch

BIN_LEN = 0.8        # m of route arc = 1 s at EnvConfig.max_speed_xy


def _segment_lengths(path, n_points):
    """path [..., L, 2], n_points [...] -> length [..., L-1] of each segment between the first n_points points."""
    length = (path[..., 1:, :] - path[..., :-1, :]).norm(dim=-1)
    index = torch.arange(length.shape[-1], device=path.device)
    return length * (index < (n_points[..., None] - 1))


def leg_lengths(paths, path_len):
    """paths [P, 3, L, 2], path_len [P, 3] -> [P, 3] polyline length of each leg."""
    return _segment_lengths(paths, path_len).sum(-1)


def point_at_arc(path, n_points, arc):
    """path [N, L, 2], n_points [N], arc [N] -> xy [N, 2] at that arc length, clamped to the two ends."""
    seg = path[:, 1:] - path[:, :-1]
    length = _segment_lengths(path, n_points)
    ends = length.cumsum(1)
    a = torch.minimum(arc.to(path.dtype).clamp(min=0.0), ends[:, -1])
    k = (ends < a[:, None]).sum(1).clamp(max=length.shape[1] - 1)[:, None]
    seg_len = length.gather(1, k).squeeze(1)
    begin = ends.gather(1, k).squeeze(1) - seg_len
    fraction = torch.where(seg_len > 0, (a - begin) / torch.where(seg_len > 0, seg_len, torch.ones_like(seg_len)),
                           torch.zeros_like(seg_len))
    kg = k[:, :, None].expand(-1, 1, 2)
    return (path.gather(1, kg) + fraction[:, None, None] * seg.gather(1, kg)).squeeze(1)


def _leg_begin(leg_len, leg):
    """leg_len [N, 3], leg [N] in 0..2 -> [N] route arc at the start of that leg."""
    ends = leg_len.cumsum(1)
    begins = torch.cat([torch.zeros_like(ends[:, :1]), ends[:, :2]], dim=1)
    return begins.gather(1, leg[:, None]).squeeze(1)


def route_bin(leg_len, goal_index, tracker_arc):
    """leg_len [N, 3], goal_index [N], tracker_arc [N] -> int64 [N] bin of the route arc reached so far."""
    leg = goal_index.clamp(max=2)
    total = _leg_begin(leg_len, leg) + tracker_arc.to(leg_len.dtype)
    return torch.floor(total / BIN_LEN).long()


class ReturnSampler:
    def __init__(self, pool, n_envs, v_max=560.0, gamma=0.99, horizon=20, memory=256, steepness=25.0,
                 explore=0.5, keep=0.1, device="cpu", seed=0):
        self.device = torch.device(device)
        self.n, self.v_max, self.gamma, self.horizon = int(n_envs), float(v_max), float(gamma), int(horizon)
        self.memory, self.steepness, self.explore, self.keep = float(memory), float(steepness), float(explore), float(keep)
        self.paths = pool.paths.to(self.device)
        self.path_len = pool.path_len.to(self.device)
        self.start = pool.start.to(self.device)
        self.leg_len = leg_lengths(self.paths, self.path_len)
        self.route_len = self.leg_len.sum(1)
        layout_bins = torch.ceil(self.route_len / BIN_LEN).long()
        self.n_bins = int(layout_bins.max())
        self.valid = torch.arange(self.n_bins, device=self.device)[None] < layout_bins[:, None]
        kw = {"dtype": torch.float64, "device": self.device}
        self.value = torch.full((self.n_bins,), self.v_max, **kw)
        self.count = torch.zeros(self.n_bins, **kw)
        self.effort = torch.zeros(self.n_bins, **kw)
        self.probs = torch.full((self.n_bins,), 1.0 / self.n_bins, **kw)
        shape = (self.n, self.horizon)
        self.ring_bin = torch.zeros(shape, dtype=torch.int64, device=self.device)
        self.ring_reward = torch.zeros(shape, **kw)
        self.ring_terminated = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.ring_clip_end = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.ring_timed_out = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.position = 0
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))

    def record(self, bin, reward, collided, success, truncated) -> None:
        """One call per iteration; bin is the PRE-step bin of the step that produced reward and the flags."""
        p = self.position
        success = success.to(self.device)
        self.ring_bin[:, p] = bin.to(self.device).clamp(0, self.n_bins - 1)
        self.ring_reward[:, p] = reward.to(self.device, torch.float64)
        self.ring_terminated[:, p] = collided.to(self.device)
        self.ring_clip_end[:, p] = success
        self.ring_timed_out[:, p] = truncated.to(self.device) & ~success
        self.position = p + 1
        if self.position == self.horizon:
            self._update()
            self.probs = self._distribution()
            self.position = 0

    def _returns(self):
        """-> (G [N, horizon], done [N, horizon]) for the full window."""
        own = self.value[self.ring_bin]
        next_value = torch.where(self.ring_clip_end, self.value.mean().expand_as(own), own)
        next_value = torch.where(self.ring_terminated, torch.zeros_like(own), next_value)
        done = self.ring_terminated | self.ring_clip_end | self.ring_timed_out
        returns = torch.empty_like(own)
        next_return = next_value[:, -1]
        for t in reversed(range(self.horizon)):
            next_return = torch.where(done[:, t], next_value[:, t], next_return)
            next_return = self.ring_reward[:, t] + self.gamma * next_return
            returns[:, t] = next_return
        return returns, done

    def _update(self) -> None:
        returns, done = self._returns()
        d = done.long()
        episode = d.cumsum(1) - d
        env = torch.arange(self.n, device=self.device)[:, None]
        keys = ((env * self.horizon + episode) * self.n_bins + self.ring_bin).flatten()
        unique, inverse = torch.unique(keys, return_inverse=True)
        zeros = torch.zeros(len(unique), dtype=torch.float64, device=self.device)
        visits = zeros.scatter_add(0, inverse, torch.ones_like(returns.flatten()))
        samples = zeros.scatter_add(0, inverse, returns.flatten()) / visits
        bins = unique % self.n_bins
        new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
        total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
        self.count = self.count.clamp(max=self.memory) + new
        self.value = torch.where(new > 0, self.value + (total - new * self.value) / self.count, self.value)

    def _distribution(self):
        focus = torch.softmax(-self.steepness * self.value / self.v_max, dim=0)
        self.effort += focus.square()
        keep_d = self.effort / self.effort.sum()
        return self.explore / self.n_bins + (1.0 - self.explore - self.keep) * focus + self.keep * keep_d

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

    def state_dict(self) -> dict:
        return {"value": self.value.clone(), "count": self.count.clone(), "effort": self.effort.clone(),
                "probs": self.probs.clone(), "ring_bin": self.ring_bin.clone(),
                "ring_reward": self.ring_reward.clone(), "ring_terminated": self.ring_terminated.clone(),
                "ring_clip_end": self.ring_clip_end.clone(), "ring_timed_out": self.ring_timed_out.clone(),
                "position": self.position, "generator": self.generator.get_state()}

    def load_state_dict(self, d: dict) -> None:
        for name in ("value", "count", "effort", "probs", "ring_bin", "ring_reward", "ring_terminated",
                     "ring_clip_end", "ring_timed_out"):
            setattr(self, name, d[name].to(self.device).clone())
        self.position = int(d["position"])
        self.generator.set_state(d["generator"].clone())
```

## EDITS to `dreamnav/gpusim/sim.py` (three replacements; indentation is spaces, exactly as shown)

### Edit 1 (in `GpuSim.__init__`) — add one line after the `tracker_arc` line

OLD:
```python
        self.tracker_arc = torch.zeros(n, dtype=torch.float64, device=self.device)
```
NEW:
```python
        self.tracker_arc = torch.zeros(n, dtype=torch.float64, device=self.device)
        self.reset_sampler = None
```

### Edit 2 (end of `reset_rows`) — add nine lines after the `tracker_arc` line (12 spaces of indentation)

OLD:
```python
            self.tracker_arc = torch.where(m, torch.zeros_like(self.tracker_arc), self.tracker_arc)
```
NEW:
```python
            self.tracker_arc = torch.where(m, torch.zeros_like(self.tracker_arc), self.tracker_arc)
            if start_override is not None:
                pos = start_override["pos"].to(**kw)
                leg = start_override["goal_index"].to(self.device)
                arc = start_override["tracker_arc"].to(dtype=torch.float64, device=self.device)
                self.rigid = RigidState(torch.where(m[:, None], pos, self.rigid.pos), self.rigid.quat,
                                        self.rigid.vel, self.rigid.ang_vel)
                self.goal_index = torch.where(m, leg, self.goal_index)
                self.tracker_leg = torch.where(m, leg, self.tracker_leg)
                self.tracker_arc = torch.where(m, arc, self.tracker_arc)
```

### Edit 3 (in `step`) — replace one line by two

OLD:
```python
            self.reset_rows(done, draw)
```
NEW:
```python
            override = self.reset_sampler.draw(done, draw) if self.reset_sampler is not None else None
            self.reset_rows(done, draw, start_override=override)
```
