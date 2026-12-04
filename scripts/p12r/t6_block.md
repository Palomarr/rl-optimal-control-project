# Task: phase 12r T6 — `DreamNavEnv.get_sim_state` / `set_sim_state` in `dreamnav/env.py`

Modify exactly ONE existing file: `dreamnav/env.py`. Add two methods to class `DreamNavEnv`, placed directly
after the existing `_state` method (which ends with `return self.aviary._getDroneStateVector(0).copy()`).
Change nothing else in `env.py`: no other line added, removed or reformatted, no new imports (`np` = numpy and
`p` = pybullet are already imported). Do not create, edit or delete any other file. Do not edit `tests/`,
`docs/`, `data/`, `runs/`, `scripts/`, `.claude/`. Do not run pytest (pybullet is not installed in your
sandbox); do not install anything. Keep the file's existing line endings.

The red test file is `tests/test_env_sim_state.py` (already in the tree; do not edit it). It must pass
(3 tests); the reviewer runs it.

**HOW TO WORK.** Transcribe the code below exactly. Do not explore the repo or "improve" anything. Keep your
thinking before the first edit under ~1000 tokens.
1. Your FIRST tool call is the `edit` that inserts the two methods after `_state`.
2. Then run `python3 -c "import ast; ast.parse(open('dreamnav/env.py').read())"`, fix if needed, stop.

## Facts about the existing class (do not change them)
- `self.drone` is a read-only `@property` returning the pybullet body id. Never assign to it.
- `self.client` is the pybullet client id; EVERY `p.` call must pass `physicsClientId=self.client`.
- `self._state()` returns a numpy vector: pos `[0:3]`, quat xyzw `[3:7]`, vel `[10:13]`, ang_vel `[13:16]`.
- `self.pid` is a `DSLPIDControl` with numpy members `last_rpy`, `integral_rpy_e`, `integral_pos_e`.
- `self.aviary` is a `CtrlAviary`; its method `_updateAndStoreKinematicInformation()` refreshes its cached state.
- Env fields: `self.yaw_target` (float), `self.goal_index`, `self.steps` (int), `self.previous_action`
  (float32[4]), `self.layout_id` (int), `self.done` (bool).

## Code to insert (exactly this, indented as a method of `DreamNavEnv`)
```python
    def get_sim_state(self):
        """Numpy copy of everything a replay from this point needs (phase 12r T6)."""
        s = self._state()
        return {"pos": s[0:3].copy(), "quat": s[3:7].copy(), "vel": s[10:13].copy(),
                "ang_vel": s[13:16].copy(),
                "last_rpy": np.array(self.pid.last_rpy, dtype=float).copy(),
                "integral_rpy_e": np.array(self.pid.integral_rpy_e, dtype=float).copy(),
                "integral_pos_e": np.array(self.pid.integral_pos_e, dtype=float).copy(),
                "yaw_target": float(self.yaw_target), "goal_index": int(self.goal_index),
                "steps": int(self.steps),
                "previous_action": np.array(self.previous_action, dtype=np.float32).copy(),
                "layout_id": int(self.layout_id), "done": bool(self.done)}

    def set_sim_state(self, s, keep=None):
        """Restore get_sim_state() output after reset(options={"layout_seed": s["layout_id"]}).

        keep: key names to SKIP (test hook)."""
        if self.layout_id != s["layout_id"]:
            raise ValueError(f"layout {self.layout_id} != saved layout {s['layout_id']}; reset to it first")
        skip = set(keep or ())
        p.resetBasePositionAndOrientation(self.drone, s["pos"].tolist(), s["quat"].tolist(),
                                          physicsClientId=self.client)
        p.resetBaseVelocity(self.drone, s["vel"].tolist(), s["ang_vel"].tolist(),
                            physicsClientId=self.client)
        self.aviary._updateAndStoreKinematicInformation()
        for k in ("last_rpy", "integral_rpy_e", "integral_pos_e"):
            if k not in skip:
                setattr(self.pid, k, s[k].copy())
        if "yaw_target" not in skip:
            self.yaw_target = float(s["yaw_target"])
        if "goal_index" not in skip:
            self.goal_index = int(s["goal_index"])
        if "steps" not in skip:
            self.steps = int(s["steps"])
        if "previous_action" not in skip:
            self.previous_action = s["previous_action"].astype(np.float32).copy()
        if "done" not in skip:
            self.done = bool(s["done"])
```

## Acceptance (the reviewer checks; you cannot run it)
- `tests/test_env_sim_state.py`: 3 passed; `tests/test_p12r_env_golden.py` still passes.
- `git diff dreamnav/env.py` shows only the inserted lines; exactly one file changed.
