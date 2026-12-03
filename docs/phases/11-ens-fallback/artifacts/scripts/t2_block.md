# Task: phase 11 T2 — per-member validity statistics (`--validity-stats`, `validity.csv`)

Edit exactly FOUR files: `dreamnav/config.py`, `dreamnav/planner.py`, `dreamnav/evaluate.py`, `dreamnav/cli.py`
(only those the patch below touches). Do not create, edit or delete any other file (no scratch files, no patch
files in the project). Do not touch `tests/`, `docs/`, `scripts/`, `data/`, `runs/`, `.claude/`. Do not run pytest
(torch is not installed in your sandbox); do not install anything. Do not reformat surrounding code. Keep LF line endings.

## Steps
1. Apply the patch below EXACTLY, hunk by hunk, by editing the files (paths relative to the repo root).
   Every `+` line must appear verbatim (same indentation, same text, same comments); every `-` line must be
   removed; context lines must stay unchanged. Line numbers in `@@` headers are approximate — locate each hunk by
   its context lines.
2. Keep exactly two blank lines between `from .model import collision_probability` and `TERMS = ...`, and two
   blank lines before `class CEMPlanner:` (the patch shows this).

## Interfaces (the specification)
```text
dreamnav/planner.py TERMS = ("nonfinite", "goal_jump", "speed", "lidar_low", "lidar_high")
                    validity_columns(members) -> ["step","n_any","n_two","n_all"] + per member m:
                        m{m}_valid, m{m}_<term> for TERMS, m{m}_hover_valid, m{m}_hover_fail_k
                    validity_row(step, stats) -> dict in validity_columns order (sums over the CEM iterations;
                        hover columns from iteration 0, where candidate 1 is the hover sequence)
                    CEMPlanner.validity_rows: None (off) | list (on; evaluate sets it to [])
                    CEMPlanner.act_calls: reset to 0 in reset(), += 1 at the top of act(); row "step" = act_calls - 1
                    _member_rollout(..., stats=None): with a dict, counts per term the candidates whose FIRST failing
                        step fails that term (same thresholds, computed in place — never copied from planner_regime)
                    _rollout(..., quorum=None, stats=None), _search(obs, quorum=None, stats=None)
                    act: stats only for the AND search; a row is appended only at a no-valid step (after the tier, if any)
dreamnav/evaluate.py evaluate(..., validity_stats=False): needs exactly one MPC controller (ValueError "validity_stats ...");
                    writes output/validity.csv = ["episode","layout_id"] + validity_columns(members) (header even if empty)
dreamnav/cli.py     evaluate --validity-stats
```

## The patch (apply exactly)
```diff
--- a/dreamnav/cli.py
+++ b/dreamnav/cli.py
@@ -97,6 +97,7 @@
     evaluation.add_argument("--stop-table", type=Path)
     evaluation.add_argument("--lead-threshold", type=float)
     evaluation.add_argument("--step-log", action="store_true")
+    evaluation.add_argument("--validity-stats", action="store_true")
     demo = sub.add_parser("demo", help="Run a visible flight or export an annotated video")
     environment_args(demo)
     planner_args(demo)
@@ -165,7 +166,8 @@
                               uncalibrated=args.uncalibrated, ensemble_config=args.ensemble_config,
                               disagreement_weight=args.disagreement_weight,
                               rule_lead=args.rule_lead, rule_clearance=args.rule_clearance,
-                              stop_table=args.stop_table, lead_threshold=args.lead_threshold, step_log=args.step_log)
+                              stop_table=args.stop_table, lead_threshold=args.lead_threshold, step_log=args.step_log,
+                              validity_stats=args.validity_stats)
         elif args.command == "demo":
             import pybullet as p
             from .env import DreamNavEnv
--- a/dreamnav/evaluate.py
+++ b/dreamnav/evaluate.py
@@ -313,7 +313,7 @@
 def evaluate(config, output, controllers, world=None, ppo=None, mpc_config=None, episodes=30, seed=0,
              split="test", layout_offset=0, log_episodes=None, log_transitions=None, allow_reserved=False,
              uncalibrated=False, ensemble_config=None, disagreement_weight=0.0, rule_lead=None, rule_clearance=None,
-             stop_table=None, lead_threshold=None, step_log=False):
+             stop_table=None, lead_threshold=None, step_log=False, validity_stats=False):
     if episodes < 1:
         raise ValueError("episodes must be positive")
     if log_episodes is not None and len(controllers) != 1:
@@ -324,6 +324,8 @@
         raise ValueError("log_transitions must be positive")
     if step_log and stop_table is None:
         raise ValueError("step_log needs stop_table")
+    if validity_stats and (len(controllers) != 1 or controllers[0] not in MPC_CONTROLLERS):
+        raise ValueError("validity_stats needs exactly one MPC controller")
     if mpc_config is not None and len(controllers) != 1 and mpc_config.valid_quorum is not None:
         raise ValueError("valid_quorum needs exactly one controller")
     torch.set_num_threads(1)
@@ -334,6 +336,7 @@
         log = EpisodeLog(log_episodes, split, config, controllers[0], seed, layout_offset, log_transitions)
     rows, paths, scene, mpc_planner, privileged, lead = [], {}, None, None, None, None
     step_rows = [] if step_log else None
+    validity, validity_members = ([] if validity_stats else None), 0
     complete = False
     try:
         env = DreamNavEnv(config)
@@ -350,6 +353,9 @@
                         controller = Controller(name, config, world, mpc_config, seed, **options)
                     mpc_planner = controller.mpc_planner
                     privileged = list(controller.privileged)
+                    if validity is not None:
+                        controller.planner.validity_rows = []
+                        validity_members = len(controller.planner.models)
                     if name == "mpc+lead-veto":
                         lead = {"threshold": float(lead_threshold), "lead_a": controller.lead_a, "lead_b": controller.lead_b}
                 else:
@@ -364,6 +370,10 @@
                                 raise ValueError(f"{error} Pass --allow-reserved (allow_reserved=True) to fly it on purpose.") from None
                         steps = {} if log is not None else None
                         row, path = run_episode(env, controller, layout_id, steps=steps, step_rows=step_rows, episode=episode)
+                        if validity is not None:
+                            validity += [{"episode": episode, "layout_id": layout_id} | item
+                                         for item in controller.planner.validity_rows]
+                            controller.planner.validity_rows.clear()
                         if log is not None:
                             log.add(env, steps, row)
                         rows.append(row)
@@ -392,6 +402,12 @@
             writer = csv.DictWriter(stream, fieldnames=STEP_COLUMNS)
             writer.writeheader()
             writer.writerows(step_rows)
+    if validity is not None:
+        from .planner import validity_columns
+        with (output / "validity.csv").open("w", newline="") as stream:
+            writer = csv.DictWriter(stream, fieldnames=["episode", "layout_id"] + validity_columns(validity_members))
+            writer.writeheader()
+            writer.writerows(validity)
     np.savez_compressed(output / "trajectories.npz", **paths)
     save_json(output / "first_course.json", scene)
     summaries = {}
--- a/dreamnav/planner.py
+++ b/dreamnav/planner.py
@@ -5,7 +5,31 @@
 from .config import MPCConfig
 from .model import collision_probability
 
 
+TERMS = ("nonfinite", "goal_jump", "speed", "lidar_low", "lidar_high")
+
+
+def validity_columns(members):
+    """Column names of one validity.csv row after "episode", "layout_id" (phase 11 stage D0)."""
+    columns = ["step", "n_any", "n_two", "n_all"]
+    for m in range(members):
+        columns += [f"m{m}_valid"] + [f"m{m}_{term}" for term in TERMS] + [f"m{m}_hover_valid", f"m{m}_hover_fail_k"]
+    return columns
+
+
+def validity_row(step, stats):
+    """One validity.csv row (without episode/layout_id) from the per-iteration dicts CEMPlanner._rollout appended."""
+    row = {"step": step, "n_any": sum(s["n_any"] for s in stats), "n_two": sum(s["n_two"] for s in stats),
+           "n_all": sum(s["n_all"] for s in stats)}
+    for m in range(len(stats[0]["members"])):
+        row[f"m{m}_valid"] = sum(s["member_valid"][m] for s in stats)
+        for term in TERMS:
+            row[f"m{m}_{term}"] = sum(s["members"][m][term] for s in stats)
+        row[f"m{m}_hover_valid"] = int(stats[0]["members"][m]["hover_fail_k"] < 0)
+        row[f"m{m}_hover_fail_k"] = stats[0]["members"][m]["hover_fail_k"]
+    return row
+
+
 class CEMPlanner:
     def __init__(self, model, env_config, config=None, seed=0, calibration=None, risk_threshold=None,
                  disagreement_weight=0.0):
@@ -31,6 +55,7 @@
                 raise ValueError(f"valid_quorum {quorum} exceeds the {members} members.")
             if disagreement_weight != 0:
                 raise ValueError("valid_quorum cannot be combined with a nonzero disagreement_weight.")
+        self.validity_rows = None
         self.device = next(self.model.parameters()).device
         self.generator = torch.Generator(device=self.device).manual_seed(seed)
         self.reset()
@@ -48,6 +73,7 @@
         self.fallback_reasons = {"non_finite_observation": 0, "no_valid_candidate": 0, "risk_above_threshold": 0}
         if self.config.valid_quorum is not None:
             self.fallback_reasons["quorum_rescue"] = 0
+        self.act_calls = 0
 
     @torch.inference_mode()
     def observe_transition(self, observation, action, goal_changed=False):
@@ -61,7 +87,7 @@
                 _, _, self.hiddens[i] = member.step(obs, act, self.hiddens[i])
         self.previous_action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
 
-    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon):
+    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon, stats=None):
         obs = observation[None].expand(n, -1)
         hidden = model.expand_hidden(hidden, n, horizon)
         score = torch.zeros(n, device=self.device)
@@ -71,6 +97,9 @@
         predictions, risks = [], []
         cfg = self.env_config
         collision_weight = cfg.collision_weight if self.config.collision_weight is None else self.config.collision_weight
+        if stats is not None:
+            stats.update({term: 0 for term in TERMS})
+            stats["hover_fail_k"] = -1
         for k in range(horizon):
             prediction, logits, hidden = model.step(obs, actions[:, k], hidden)
             risk = collision_probability(logits, a, b)
@@ -80,6 +109,18 @@
             plausible &= (prediction[:, 32:35].norm(dim=-1) < 4)
             plausible &= (prediction[:, :32].min(-1).values > -.25)
             plausible &= (prediction[:, :32].max(-1).values < cfg.lidar_range + .5)
+            if stats is not None:
+                # Phase 11 D0: attribute each candidate's first failing step to the terms that fail there.
+                newly = valid & ~(finite & plausible)
+                failing = {"nonfinite": ~finite,
+                           "goal_jump": ~((prediction[:, 41:44] - obs[:, 41:44]).norm(dim=-1) < .6),
+                           "speed": ~(prediction[:, 32:35].norm(dim=-1) < 4),
+                           "lidar_low": ~(prediction[:, :32].min(-1).values > -.25),
+                           "lidar_high": ~(prediction[:, :32].max(-1).values < cfg.lidar_range + .5)}
+                for term in TERMS:
+                    stats[term] += int((newly & failing[term]).sum())
+                if stats["hover_fail_k"] < 0 and bool(newly[1]):
+                    stats["hover_fail_k"] = k
             valid &= finite & plausible
             prediction = torch.nan_to_num(prediction)
             risk = torch.nan_to_num(risk, nan=1.)
@@ -99,16 +140,19 @@
         return score, valid, predictions, risks
 
     @torch.inference_mode()
-    def _rollout(self, observation, actions, quorum=None):
+    def _rollout(self, observation, actions, quorum=None, stats=None):
         n, horizon, _ = actions.shape
         scores, valids, predictions, risks = [], [], [], []
+        member_stats = []
         for model, hidden, (a, b) in zip(self.models, self.hiddens, self.calibration):
+            one = None if stats is None else {}
             score, valid, member_predictions, member_risks = self._member_rollout(
-                model, hidden, a, b, observation, actions, n, horizon)
+                model, hidden, a, b, observation, actions, n, horizon, stats=one)
             scores.append(score)
             valids.append(valid)
             predictions.append(torch.stack(member_predictions, 1))
             risks.append(torch.stack(member_risks, 1))
+            member_stats.append(one)
         if quorum is None or quorum >= len(self.models):
             score = torch.stack(scores).mean(0)
             if self.disagreement_weight != 0 and len(self.models) > 1:
@@ -126,9 +170,14 @@
             masked = torch.where(stacked, torch.stack(scores), torch.zeros((), device=self.device))
             score = masked.sum(0) / count.clamp_min(1)
         score[~valid] = -torch.inf
+        if stats is not None:
+            counts = torch.stack(valids).sum(0)
+            stats.append({"n_any": int((counts >= 1).sum()), "n_two": int((counts >= 2).sum()),
+                          "n_all": int((counts == len(valids)).sum()),
+                          "member_valid": [int(v.sum()) for v in valids], "members": member_stats})
         return score, predictions[0], torch.stack(risks).mean(0)
 
-    def _search(self, obs, quorum=None):
+    def _search(self, obs, quorum=None, stats=None):
         cfg = self.config
         mean = self.mean.clone()
         std = torch.full_like(mean, .6)
@@ -139,10 +188,10 @@
             actions = (mean + std * noise).clamp(-1, 1)
             actions[0] = mean.clamp(-1, 1)
             actions[1].zero_()  # Include a hover candidate.
-            if quorum is None:
+            if quorum is None and stats is None:
                 scores, predictions, risks = self._rollout(obs, actions)
             else:
-                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum)
+                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum, stats=stats)
             valid_count = int(torch.isfinite(scores).sum())
             if valid_count == 0:
                 continue
@@ -160,19 +209,23 @@
 
     @torch.inference_mode()
     def act(self, observation):
+        self.act_calls += 1
         if not np.isfinite(observation).all():
             self.fallbacks += 1
             self.fallback_reasons["non_finite_observation"] += 1
             self.last_predictions = None
             return np.zeros(4, dtype=np.float32)
         obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
-        best_sequence, best_prediction, best_risk = self._search(obs)
+        stats = None if self.validity_rows is None else []
+        best_sequence, best_prediction, best_risk = self._search(obs, stats=stats)
         quorum = self.config.valid_quorum
         if best_sequence is None and quorum is not None and quorum < len(self.models):
             best_sequence, best_prediction, best_risk = self._search(obs, quorum=quorum)
             if best_sequence is not None:
                 self.fallback_reasons["quorum_rescue"] += 1
         if best_sequence is None:
+            if stats is not None:
+                self.validity_rows.append(validity_row(self.act_calls - 1, stats))
             self.fallbacks += 1
             self.fallback_reasons["no_valid_candidate"] += 1
             self.last_predictions = None
```

## Acceptance (self-check before you finish; paste the output)
1. `git diff --stat` lists only files under `dreamnav/` that the patch names; `git status --porcelain` shows no new files.
2. `python3 -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]" dreamnav/config.py dreamnav/planner.py dreamnav/evaluate.py dreamnav/cli.py`
   exits 0 (syntax only; torch is not available, do not import the package).
3. `grep -n "^TERMS\|^def validity_columns\|^def validity_row\|act_calls\|validity_rows" dreamnav/planner.py` — paste the output.
4. Paste `git diff` for dreamnav/planner.py in full.
