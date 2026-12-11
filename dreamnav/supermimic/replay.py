"""Replay buffer for the SuperMimic reproduction (phase 12r Part 2 T4)."""

import torch

FIELDS = {"full": (20, torch.float32), "action": (4, torch.float32), "prev_action": (4, torch.float32),
          "layout_index": ((), torch.int64), "goal_index": ((), torch.int64),
          "tracker_leg": ((), torch.int64), "tracker_arc": ((), torch.float64),
          "terminated": ((), torch.bool), "truncated": ((), torch.bool)}


def _shape(s):
    return (s,) if isinstance(s, int) else tuple(s)


class ReplayBuffer:
    """Per-env FIFO of transitions; all envs share one write column."""

    def __init__(self, n_envs: int, capacity: int = 1000, device="cpu", seed: int = 0):
        self.n_envs, self.capacity = int(n_envs), int(capacity)
        self.device = torch.device(device)
        self.storage = {k: torch.zeros((self.n_envs, self.capacity, *_shape(s)), dtype=dt, device=self.device)
                        for k, (s, dt) in FIELDS.items()}
        self.col = 0
        self.num_transitions = 0
        self.generator = torch.Generator(self.device)
        self.generator.manual_seed(int(seed))

    def insert(self, row):
        """row: each value [n_envs, *shape]."""
        for k, (_, dt) in FIELDS.items():
            self.storage[k][:, self.col] = row[k].detach().to(device=self.device, dtype=dt)
        self.col = (self.col + 1) % self.capacity
        self.num_transitions = min(self.num_transitions + 1, self.capacity)

    def _cols(self, rows):
        """Chronological row index (0 = oldest) -> storage column."""
        base = self.col if self.num_transitions == self.capacity else 0
        return (base + rows) % self.capacity

    def _done(self):
        """[n_envs, num_transitions] bool, chronological."""
        cols = self._cols(torch.arange(self.num_transitions, device=self.device))
        return (self.storage["terminated"] | self.storage["truncated"])[:, cols]

    def _gather(self, env, rows):
        cols = self._cols(rows)
        return {k: v[env[:, None], cols] for k, v in self.storage.items()}

    def sample(self, length: int, batch: int, generator=None):
        """Values [batch, length, *shape]: windows with no done before their last frame."""
        g = self.generator if generator is None else generator
        n, L = self.num_transitions, int(length)
        if n < L:
            raise ValueError(f"replay holds {n} rows per env, fewer than the window length {L}")
        done = self._done().long()
        count = torch.cat([torch.zeros_like(done[:, :1]), done.cumsum(1)], dim=1)   # count[e, i] = dones in rows < i
        starts = n - L + 1
        valid = (count[:, L - 1:L - 1 + starts] - count[:, :starts]) == 0           # no done in frames 0..L-2
        env_ok = valid.any(1)
        if not bool(env_ok.any()):
            raise ValueError(f"no env has a valid window of length {L}")
        env = torch.multinomial(env_ok.double(), int(batch), replacement=True, generator=g)
        start = torch.multinomial(valid[env].double(), 1, generator=g).squeeze(1)
        rows = start[:, None] + torch.arange(L, device=self.device)
        return self._gather(env, rows)

    def _causal_rows(self, env, end, history: int):
        """env [B], end [B] (chronological end frame) -> (chronological rows [B, H] int64, pad [B, H] bool)."""
        H = int(history)
        idx = end[:, None] - (H - 1) + torch.arange(H, device=self.device)
        done = self._done()
        ar = torch.arange(done.shape[1], device=self.device).expand_as(done)
        latest = torch.where(done, ar, torch.full_like(ar, -1)).cummax(dim=1).values   # latest done at or before i
        before = torch.cat([torch.full_like(latest[:, :1], -1), latest[:, :-1]], dim=1)  # strictly before i
        lo = before[env, end] + 1
        return torch.maximum(idx, lo[:, None]), idx < lo[:, None]

    def sample_causal(self, history: int, batch: int):
        """([batch, history, *shape], pad [batch, history] bool); (env, end frame) uniform over filled rows."""
        n = self.num_transitions
        if n == 0:
            raise ValueError("replay is empty")
        env = torch.randint(0, self.n_envs, (int(batch),), generator=self.generator, device=self.device)
        end = torch.randint(0, n, (int(batch),), generator=self.generator, device=self.device)
        rows, pad = self._causal_rows(env, end, history)
        return self._gather(env, rows), pad

    def state_dict(self):
        return {"storage": {k: v.clone() for k, v in self.storage.items()}, "col": self.col,
                "num_transitions": self.num_transitions, "generator": self.generator.get_state()}

    def load_state_dict(self, d):
        for k, v in self.storage.items():
            v.copy_(d["storage"][k])
        self.col, self.num_transitions = int(d["col"]), int(d["num_transitions"])
        self.generator.set_state(d["generator"].clone())
