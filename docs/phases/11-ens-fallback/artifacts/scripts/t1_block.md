# Task: phase 11 T1 — tiered validity quorum (`valid_quorum`)

Edit exactly FOUR files: `dreamnav/config.py`, `dreamnav/planner.py`, `dreamnav/evaluate.py`, `dreamnav/cli.py`.
Do not create, edit or delete any other file (no scratch files, no patch files in the project). Do not touch
`tests/`, `docs/`, `scripts/`, `data/`, `runs/`, `.claude/`. Do not run pytest (torch is not installed in your
sandbox); do not install anything. Do not reformat surrounding code. Keep LF line endings.

## Steps
1. Apply the patch below EXACTLY, hunk by hunk, by editing the four files (paths relative to the repo root).
   Every `+` line must appear verbatim (same indentation, same text, same comments); every `-` line must be
   removed; context lines must stay unchanged. Line numbers in `@@` headers are approximate — locate each hunk by
   its context lines.
2. In `dreamnav/planner.py` the old body of `act` (from `cfg = self.config` through the `best_risk = float(risks[winner, 0])`
   line inside the CEM loop) becomes the body of the new method `_search(self, obs, quorum=None)`, which ends with
   `return best_sequence, best_prediction, best_risk`. Move those lines, do not retype or change them, except for the
   one `_rollout` call replaced by the `if quorum is None: ... else: ...` shown in the patch. The rest of `act` after the
   CEM loop (from `if best_sequence is None:` onward) stays exactly as it is.
3. Note the first planner.py hunk removes ONE of the two blank lines between the imports and `class CEMPlanner:`.
   Apply it as written.

## Interfaces (the specification)
```text
dreamnav/config.py  MPCConfig.valid_quorum: int | None = None
                    __post_init__: not None and (bool, non-int, or < 1) -> ValueError("valid_quorum must be None or an integer >= 1.")
dreamnav/planner.py CEMPlanner.__init__: valid_quorum set and members < 2 -> ValueError("valid_quorum needs two or more members ...")
                                          valid_quorum > members -> ValueError("valid_quorum {q} exceeds the {m} members.")
                                          valid_quorum set and disagreement_weight != 0 -> ValueError("valid_quorum cannot be combined ...")
                    CEMPlanner.reset: fallback_reasons gains "quorum_rescue": 0 only when valid_quorum is not None
                    CEMPlanner._rollout(observation, actions, quorum=None) -> (score, predictions[0], mean risk)
                        quorum None or >= members: unchanged AND path (bit-identical)
                        else valid = (#members accepting) >= quorum; score = torch.where-masked mean over accepting members
                    CEMPlanner._search(obs, quorum=None) -> (best_sequence, best_prediction, best_risk)   [extracted CEM loop]
                        calls self._rollout(obs, actions) with exactly two arguments when quorum is None (monkeypatch compat)
                    CEMPlanner.act: AND search; if nothing valid and quorum < members: one re-run _search(obs, quorum=quorum);
                        found -> fallback_reasons["quorum_rescue"] += 1 (no fallback counted); else unchanged hover fallback
dreamnav/evaluate.py Controller.__init__: mpc_planner["valid_quorum"] = K only when K is not None
                    run_episode: row["quorum_rescues"] appended last only when the planner has the key
                    evaluate: valid_quorum set and len(controllers) != 1 -> ValueError("valid_quorum needs exactly one controller")
dreamnav/cli.py     planner_args: --valid-quorum (int, default None) -> MPCConfig(valid_quorum=...)
```
Not touched: `EnvConfig`, `config_dict`, `_member_rollout`, `observe_transition`, the risk check in `act`,
every other module.

## The patch (apply exactly)
```diff
--- a/dreamnav/cli.py
+++ b/dreamnav/cli.py
@@ -23,6 +23,7 @@
     parser.add_argument("--ensemble-config")
     parser.add_argument("--disagreement-weight", type=float, default=0.0)
     parser.add_argument("--collision-weight", type=float, default=None)
+    parser.add_argument("--valid-quorum", type=int, default=None)
 
 
 def main():
@@ -136,7 +137,7 @@
             config = EnvConfig(scenario=args.scenario, waypoints=args.waypoints, max_steps=args.max_steps)
         if hasattr(args, "horizon"):
             mpc = MPCConfig(horizon=args.horizon, candidates=args.candidates, elites=args.elites, iterations=args.iterations,
-                            collision_weight=args.collision_weight)
+                            collision_weight=args.collision_weight, valid_quorum=args.valid_quorum)
         if args.command == "collect":
             from .data import collect
             result = collect(args.data, config, args.split, args.transitions, args.seed, pilots=args.pilots, eval_only=args.eval_only)
--- a/dreamnav/config.py
+++ b/dreamnav/config.py
@@ -64,12 +64,16 @@
     min_std: float = 0.08
     risk_threshold: float = 0.85
     collision_weight: float | None = None  # None -> the EnvConfig's collision_weight
+    valid_quorum: int | None = None  # phase 11: None -> AND only; K -> AND, then K-of-members where AND finds nothing
 
     def __post_init__(self):
         if self.horizon < 1 or self.iterations < 1 or not 2 <= self.elites <= self.candidates:
             raise ValueError("MPC needs positive horizon/iterations and 2 <= elites <= candidates.")
         if self.collision_weight is not None and not self.collision_weight >= 0:
             raise ValueError("collision_weight must be None or >= 0.")
+        if self.valid_quorum is not None and (isinstance(self.valid_quorum, bool) or not isinstance(self.valid_quorum, int)
+                                              or self.valid_quorum < 1):
+            raise ValueError("valid_quorum must be None or an integer >= 1.")
 
 
 def save_json(path, value):
--- a/dreamnav/evaluate.py
+++ b/dreamnav/evaluate.py
@@ -105,6 +105,8 @@
             self.mpc_planner = {"members": paths, "calibration": [list(pair) for pair in calibrations],
                                 "risk_threshold": self.planner.risk_threshold, "uncalibrated": bool(uncalibrated),
                                 "disagreement_weight": float(disagreement_weight)}
+            if self.planner.config.valid_quorum is not None:
+                self.mpc_planner["valid_quorum"] = self.planner.config.valid_quorum
             self.training_transitions = metadata[0]["train_transitions"]
             if name == "mpc+rule":
                 if rule_lead is None or rule_clearance is None:
@@ -262,6 +264,8 @@
            "fallbacks_non_finite": controller.planner.fallback_reasons["non_finite_observation"] if controller.planner else 0,
            "training_transitions": controller.training_transitions,
            "rule_hovers": getattr(controller, "rule_hovers", 0), "vetoed_steps": getattr(controller, "vetoed_steps", 0)}
+    if controller.planner is not None and "quorum_rescue" in controller.planner.fallback_reasons:
+        row["quorum_rescues"] = controller.planner.fallback_reasons["quorum_rescue"]
     return row, np.asarray(env.trajectory)
 
 
@@ -320,6 +324,8 @@
         raise ValueError("log_transitions must be positive")
     if step_log and stop_table is None:
         raise ValueError("step_log needs stop_table")
+    if mpc_config is not None and len(controllers) != 1 and mpc_config.valid_quorum is not None:
+        raise ValueError("valid_quorum needs exactly one controller")
     torch.set_num_threads(1)
     output = Path(output)
     output.mkdir(parents=True, exist_ok=True)
--- a/dreamnav/planner.py
+++ b/dreamnav/planner.py
@@ -5,7 +5,6 @@
 from .config import MPCConfig
 from .model import collision_probability
 
-
 class CEMPlanner:
     def __init__(self, model, env_config, config=None, seed=0, calibration=None, risk_threshold=None,
                  disagreement_weight=0.0):
@@ -24,6 +23,14 @@
         self.config = config or MPCConfig()
         self.risk_threshold = self.config.risk_threshold if risk_threshold is None else risk_threshold
         self.disagreement_weight = disagreement_weight
+        quorum = self.config.valid_quorum
+        if quorum is not None:
+            if members < 2:
+                raise ValueError("valid_quorum needs two or more members (--world checkpoints).")
+            if quorum > members:
+                raise ValueError(f"valid_quorum {quorum} exceeds the {members} members.")
+            if disagreement_weight != 0:
+                raise ValueError("valid_quorum cannot be combined with a nonzero disagreement_weight.")
         self.device = next(self.model.parameters()).device
         self.generator = torch.Generator(device=self.device).manual_seed(seed)
         self.reset()
@@ -39,6 +46,8 @@
         self.last_predictions = None
         self.fallbacks = 0
         self.fallback_reasons = {"non_finite_observation": 0, "no_valid_candidate": 0, "risk_above_threshold": 0}
+        if self.config.valid_quorum is not None:
+            self.fallback_reasons["quorum_rescue"] = 0
 
     @torch.inference_mode()
     def observe_transition(self, observation, action, goal_changed=False):
@@ -90,7 +99,7 @@
         return score, valid, predictions, risks
 
     @torch.inference_mode()
-    def _rollout(self, observation, actions):
+    def _rollout(self, observation, actions, quorum=None):
         n, horizon, _ = actions.shape
         scores, valids, predictions, risks = [], [], [], []
         for model, hidden, (a, b) in zip(self.models, self.hiddens, self.calibration):
@@ -100,24 +109,26 @@
             valids.append(valid)
             predictions.append(torch.stack(member_predictions, 1))
             risks.append(torch.stack(member_risks, 1))
-        score = torch.stack(scores).mean(0)
-        if self.disagreement_weight != 0 and len(self.models) > 1:
-            ranges = [p[..., :32] for p in predictions]
-            score = score - self.disagreement_weight * torch.stack(ranges).std(0, unbiased=False).mean((1, 2))
-        valid = valids[0]
-        for member_valid in valids[1:]:
-            valid = valid & member_valid
+        if quorum is None or quorum >= len(self.models):
+            score = torch.stack(scores).mean(0)
+            if self.disagreement_weight != 0 and len(self.models) > 1:
+                ranges = [p[..., :32] for p in predictions]
+                score = score - self.disagreement_weight * torch.stack(ranges).std(0, unbiased=False).mean((1, 2))
+            valid = valids[0]
+            for member_valid in valids[1:]:
+                valid = valid & member_valid
+        else:
+            # Phase 11 tier: valid under at least `quorum` members; score = mean over the members that accept.
+            # torch.where, never score * valid: a rejected member's score can be +-inf or NaN.
+            stacked = torch.stack(valids)
+            count = stacked.sum(0)
+            valid = count >= quorum
+            masked = torch.where(stacked, torch.stack(scores), torch.zeros((), device=self.device))
+            score = masked.sum(0) / count.clamp_min(1)
         score[~valid] = -torch.inf
         return score, predictions[0], torch.stack(risks).mean(0)
 
-    @torch.inference_mode()
-    def act(self, observation):
-        if not np.isfinite(observation).all():
-            self.fallbacks += 1
-            self.fallback_reasons["non_finite_observation"] += 1
-            self.last_predictions = None
-            return np.zeros(4, dtype=np.float32)
-        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
+    def _search(self, obs, quorum=None):
         cfg = self.config
         mean = self.mean.clone()
         std = torch.full_like(mean, .6)
@@ -128,7 +139,10 @@
             actions = (mean + std * noise).clamp(-1, 1)
             actions[0] = mean.clamp(-1, 1)
             actions[1].zero_()  # Include a hover candidate.
-            scores, predictions, risks = self._rollout(obs, actions)
+            if quorum is None:
+                scores, predictions, risks = self._rollout(obs, actions)
+            else:
+                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum)
             valid_count = int(torch.isfinite(scores).sum())
             if valid_count == 0:
                 continue
@@ -142,6 +156,22 @@
                 best_sequence = actions[winner].clone()
                 best_prediction = predictions[elite_ids[:8]].clone()
                 best_risk = float(risks[winner, 0])
+        return best_sequence, best_prediction, best_risk
+
+    @torch.inference_mode()
+    def act(self, observation):
+        if not np.isfinite(observation).all():
+            self.fallbacks += 1
+            self.fallback_reasons["non_finite_observation"] += 1
+            self.last_predictions = None
+            return np.zeros(4, dtype=np.float32)
+        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
+        best_sequence, best_prediction, best_risk = self._search(obs)
+        quorum = self.config.valid_quorum
+        if best_sequence is None and quorum is not None and quorum < len(self.models):
+            best_sequence, best_prediction, best_risk = self._search(obs, quorum=quorum)
+            if best_sequence is not None:
+                self.fallback_reasons["quorum_rescue"] += 1
         if best_sequence is None:
             self.fallbacks += 1
             self.fallback_reasons["no_valid_candidate"] += 1
```

## Acceptance (self-check before you finish; paste the output)
1. `git diff --stat` lists exactly the 4 files above and nothing else; `git status --porcelain` shows no new files.
2. `python3 -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]" dreamnav/config.py dreamnav/planner.py dreamnav/evaluate.py dreamnav/cli.py`
   exits 0 (syntax only; torch is not available, do not import the package).
3. `grep -n "_rollout(obs, actions" dreamnav/planner.py` prints exactly two lines: one with two arguments, one with `quorum=quorum`.
4. `grep -n "def _search\|def act\|quorum_rescue" dreamnav/planner.py` — paste the output.
5. Paste `git diff` for dreamnav/planner.py in full.
