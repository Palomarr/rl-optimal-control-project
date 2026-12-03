# Task: phase 11 T3 — best-by-mean-score fallback comparator (`--fallback-action best-mean`)

Edit exactly FOUR files: `dreamnav/config.py`, `dreamnav/planner.py`, `dreamnav/evaluate.py`, `dreamnav/cli.py`.
Do not create, edit or delete any other file (no scratch files, no patch files in the project). Do not touch
`tests/`, `docs/`, `scripts/`, `data/`, `runs/`, `.claude/`. Do not run pytest (torch is not installed in your
sandbox); do not install anything. Do not reformat surrounding code. Keep LF line endings. Keep two blank lines
before every top-level `def`/`class`.

## Steps
1. Apply the patch below EXACTLY, hunk by hunk, by editing the four files (paths relative to the repo root).
   Every `+` line must appear verbatim (same indentation, same text, same comments); every `-` line must be
   removed; context lines must stay unchanged. Line numbers in `@@` headers are approximate (off by about one
   line) — locate each hunk by its context lines.

## Interfaces (the specification)
```text
dreamnav/config.py  MPCConfig.fallback_action: str = "hover"; __post_init__: not in ("hover","best-mean") -> ValueError;
                    "best-mean" with valid_quorum not None -> ValueError (both messages contain "fallback_action")
dreamnav/planner.py __init__: fallback_action "best-mean" and disagreement_weight != 0 -> ValueError("fallback_action ...")
                    reset: fallback_reasons gains "best_mean": 0 only when fallback_action == "best-mean"
                    _member_rollout(..., stats=None, finite_out=None): with a list, appends the (n,) bool "finite at
                        every step" mask (the existing `finite` term AND-ed over k); scores/validity unchanged
                    _rollout(..., quorum=None, stats=None, pick=None): with a list, appends one (n,) tensor =
                        torch.where(all-member finite & isfinite(plain mean) & first action non-zero, plain mean, -inf),
                        computed before `score[~valid] = -inf`; the returned (score, predictions[0], risk) unchanged
                    _search(obs, quorum=None, stats=None, pick=None): pick = None | dict; per round, the round's best
                        kept candidate replaces pick["score","sequence","prediction","risk"] when strictly better;
                        calls self._rollout(obs, actions) with exactly two arguments when quorum, stats, pick are None
                    act: pick = {} only when fallback_action == "best-mean"; after the tier block:
                        picked = best_sequence is None and bool(pick) -> best_* = pick's; then the unchanged code;
                        after `self.mean = ...` of a flown step: picked -> fallback_reasons["best_mean"] += 1
dreamnav/evaluate.py mpc_planner["fallback_action"] only when != "hover"; row["best_mean_picks"] last, only when set;
                    the one-controller check covers both flags ("valid_quorum and fallback_action need exactly one controller")
dreamnav/cli.py     planner_args --fallback-action (default "hover"; validated by MPCConfig, so a bad value exits 2)
```

## The patch (apply exactly)
```diff
--- a/dreamnav/cli.py
+++ b/dreamnav/cli.py
@@ -24,6 +24,7 @@ def planner_args(parser):
     parser.add_argument("--disagreement-weight", type=float, default=0.0)
     parser.add_argument("--collision-weight", type=float, default=None)
     parser.add_argument("--valid-quorum", type=int, default=None)
+    parser.add_argument("--fallback-action", default="hover")
 
 
 def main():
@@ -138,7 +139,8 @@ def _main():
             config = EnvConfig(scenario=args.scenario, waypoints=args.waypoints, max_steps=args.max_steps)
         if hasattr(args, "horizon"):
             mpc = MPCConfig(horizon=args.horizon, candidates=args.candidates, elites=args.elites, iterations=args.iterations,
-                            collision_weight=args.collision_weight, valid_quorum=args.valid_quorum)
+                            collision_weight=args.collision_weight, valid_quorum=args.valid_quorum,
+                            fallback_action=args.fallback_action)
         if args.command == "collect":
             from .data import collect
             result = collect(args.data, config, args.split, args.transitions, args.seed, pilots=args.pilots, eval_only=args.eval_only)
--- a/dreamnav/config.py
+++ b/dreamnav/config.py
@@ -65,6 +65,7 @@ class MPCConfig:
     risk_threshold: float = 0.85
     collision_weight: float | None = None  # None -> the EnvConfig's collision_weight
     valid_quorum: int | None = None  # phase 11: None -> AND only; K -> AND, then K-of-members where AND finds nothing
+    fallback_action: str = "hover"  # phase 11 comparator: "best-mean" flies the best finite mean-score candidate
 
     def __post_init__(self):
         if self.horizon < 1 or self.iterations < 1 or not 2 <= self.elites <= self.candidates:
@@ -74,6 +75,10 @@ class MPCConfig:
         if self.valid_quorum is not None and (isinstance(self.valid_quorum, bool) or not isinstance(self.valid_quorum, int)
                                               or self.valid_quorum < 1):
             raise ValueError("valid_quorum must be None or an integer >= 1.")
+        if self.fallback_action not in ("hover", "best-mean"):
+            raise ValueError("fallback_action must be 'hover' or 'best-mean'.")
+        if self.fallback_action != "hover" and self.valid_quorum is not None:
+            raise ValueError("fallback_action 'best-mean' cannot be combined with valid_quorum.")
 
 
 def save_json(path, value):
--- a/dreamnav/evaluate.py
+++ b/dreamnav/evaluate.py
@@ -107,6 +107,8 @@ class Controller:
                                 "disagreement_weight": float(disagreement_weight)}
             if self.planner.config.valid_quorum is not None:
                 self.mpc_planner["valid_quorum"] = self.planner.config.valid_quorum
+            if self.planner.config.fallback_action != "hover":
+                self.mpc_planner["fallback_action"] = self.planner.config.fallback_action
             self.training_transitions = metadata[0]["train_transitions"]
             if name == "mpc+rule":
                 if rule_lead is None or rule_clearance is None:
@@ -266,6 +268,8 @@ def run_episode(env, controller, seed, video=None, realtime=False, steps=None, s
            "rule_hovers": getattr(controller, "rule_hovers", 0), "vetoed_steps": getattr(controller, "vetoed_steps", 0)}
     if controller.planner is not None and "quorum_rescue" in controller.planner.fallback_reasons:
         row["quorum_rescues"] = controller.planner.fallback_reasons["quorum_rescue"]
+    if controller.planner is not None and "best_mean" in controller.planner.fallback_reasons:
+        row["best_mean_picks"] = controller.planner.fallback_reasons["best_mean"]
     return row, np.asarray(env.trajectory)
 
 
@@ -326,8 +330,9 @@ def evaluate(config, output, controllers, world=None, ppo=None, mpc_config=None,
         raise ValueError("step_log needs stop_table")
     if validity_stats and (len(controllers) != 1 or controllers[0] not in MPC_CONTROLLERS):
         raise ValueError("validity_stats needs exactly one MPC controller")
-    if mpc_config is not None and len(controllers) != 1 and mpc_config.valid_quorum is not None:
-        raise ValueError("valid_quorum needs exactly one controller")
+    if mpc_config is not None and len(controllers) != 1 and (
+            mpc_config.valid_quorum is not None or mpc_config.fallback_action != "hover"):
+        raise ValueError("valid_quorum and fallback_action need exactly one controller")
     torch.set_num_threads(1)
     output = Path(output)
     output.mkdir(parents=True, exist_ok=True)
--- a/dreamnav/planner.py
+++ b/dreamnav/planner.py
@@ -55,6 +55,8 @@ class CEMPlanner:
                 raise ValueError(f"valid_quorum {quorum} exceeds the {members} members.")
             if disagreement_weight != 0:
                 raise ValueError("valid_quorum cannot be combined with a nonzero disagreement_weight.")
+        if self.config.fallback_action == "best-mean" and disagreement_weight != 0:
+            raise ValueError("fallback_action 'best-mean' cannot be combined with a nonzero disagreement_weight.")
         self.validity_rows = None
         self.device = next(self.model.parameters()).device
         self.generator = torch.Generator(device=self.device).manual_seed(seed)
@@ -73,6 +75,8 @@ class CEMPlanner:
         self.fallback_reasons = {"non_finite_observation": 0, "no_valid_candidate": 0, "risk_above_threshold": 0}
         if self.config.valid_quorum is not None:
             self.fallback_reasons["quorum_rescue"] = 0
+        if self.config.fallback_action == "best-mean":
+            self.fallback_reasons["best_mean"] = 0
         self.act_calls = 0
 
     @torch.inference_mode()
@@ -87,11 +91,12 @@ class CEMPlanner:
                 _, _, self.hiddens[i] = member.step(obs, act, self.hiddens[i])
         self.previous_action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
 
-    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon, stats=None):
+    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon, stats=None, finite_out=None):
         obs = observation[None].expand(n, -1)
         hidden = model.expand_hidden(hidden, n, horizon)
         score = torch.zeros(n, device=self.device)
         valid = torch.ones(n, dtype=torch.bool, device=self.device)
+        all_finite = torch.ones(n, dtype=torch.bool, device=self.device)
         survival = torch.ones(n, device=self.device)
         previous = self.previous_action[None].expand(n, -1)
         predictions, risks = [], []
@@ -122,6 +127,7 @@ class CEMPlanner:
                 if stats["hover_fail_k"] < 0 and bool(newly[1]):
                     stats["hover_fail_k"] = k
             valid &= finite & plausible
+            all_finite &= finite
             prediction = torch.nan_to_num(prediction)
             risk = torch.nan_to_num(risk, nan=1.)
             progress = obs[:, 41:44].norm(dim=-1) - prediction[:, 41:44].norm(dim=-1)
@@ -137,17 +143,20 @@ class CEMPlanner:
             predictions.append(prediction)
             risks.append(risk)
             obs, previous = prediction, actions[:, k]
+        if finite_out is not None:
+            finite_out.append(all_finite)
         return score, valid, predictions, risks
 
     @torch.inference_mode()
-    def _rollout(self, observation, actions, quorum=None, stats=None):
+    def _rollout(self, observation, actions, quorum=None, stats=None, pick=None):
         n, horizon, _ = actions.shape
         scores, valids, predictions, risks = [], [], [], []
-        member_stats = []
+        member_stats, finites = [], []
         for model, hidden, (a, b) in zip(self.models, self.hiddens, self.calibration):
             one = None if stats is None else {}
             score, valid, member_predictions, member_risks = self._member_rollout(
-                model, hidden, a, b, observation, actions, n, horizon, stats=one)
+                model, hidden, a, b, observation, actions, n, horizon, stats=one,
+                finite_out=None if pick is None else finites)
             scores.append(score)
             valids.append(valid)
             predictions.append(torch.stack(member_predictions, 1))
@@ -169,6 +178,13 @@ class CEMPlanner:
             valid = count >= quorum
             masked = torch.where(stacked, torch.stack(scores), torch.zeros((), device=self.device))
             score = masked.sum(0) / count.clamp_min(1)
+        if pick is not None:
+            # Phase 11 comparator pool: plain member-mean score, plausibility ignored, but only candidates whose
+            # forecasts and risks are finite under every member and whose first action is not all zero.
+            # torch.where, never a product: a masked score can be +-inf or NaN.
+            plain = torch.stack(scores).mean(0)
+            keep = torch.stack(finites).all(0) & torch.isfinite(plain) & (actions[:, 0] != 0).any(-1)
+            pick.append(torch.where(keep, plain, torch.full_like(plain, -torch.inf)))
         score[~valid] = -torch.inf
         if stats is not None:
             counts = torch.stack(valids).sum(0)
@@ -177,7 +193,7 @@ class CEMPlanner:
                           "member_valid": [int(v.sum()) for v in valids], "members": member_stats})
         return score, predictions[0], torch.stack(risks).mean(0)
 
-    def _search(self, obs, quorum=None, stats=None):
+    def _search(self, obs, quorum=None, stats=None, pick=None):
         cfg = self.config
         mean = self.mean.clone()
         std = torch.full_like(mean, .6)
@@ -188,10 +204,19 @@ class CEMPlanner:
             actions = (mean + std * noise).clamp(-1, 1)
             actions[0] = mean.clamp(-1, 1)
             actions[1].zero_()  # Include a hover candidate.
-            if quorum is None and stats is None:
+            pool = None if pick is None else []
+            if quorum is None and stats is None and pool is None:
                 scores, predictions, risks = self._rollout(obs, actions)
             else:
-                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum, stats=stats)
+                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum, stats=stats, pick=pool)
+            if pool is not None:
+                finite_count = int(torch.isfinite(pool[0]).sum())
+                if finite_count > 0:
+                    pick_ids = pool[0].topk(min(cfg.elites, finite_count)).indices
+                    top = int(pick_ids[0])
+                    if float(pool[0][top]) > pick.get("score", -float("inf")):
+                        pick.update(score=float(pool[0][top]), sequence=actions[top].clone(),
+                                    prediction=predictions[pick_ids[:8]].clone(), risk=float(risks[top, 0]))
             valid_count = int(torch.isfinite(scores).sum())
             if valid_count == 0:
                 continue
@@ -217,12 +242,16 @@ class CEMPlanner:
             return np.zeros(4, dtype=np.float32)
         obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
         stats = None if self.validity_rows is None else []
-        best_sequence, best_prediction, best_risk = self._search(obs, stats=stats)
+        pick = {} if self.config.fallback_action == "best-mean" else None
+        best_sequence, best_prediction, best_risk = self._search(obs, stats=stats, pick=pick)
         quorum = self.config.valid_quorum
         if best_sequence is None and quorum is not None and quorum < len(self.models):
             best_sequence, best_prediction, best_risk = self._search(obs, quorum=quorum)
             if best_sequence is not None:
                 self.fallback_reasons["quorum_rescue"] += 1
+        picked = best_sequence is None and bool(pick)
+        if picked:
+            best_sequence, best_prediction, best_risk = pick["sequence"], pick["prediction"], pick["risk"]
         if best_sequence is None:
             if stats is not None:
                 self.validity_rows.append(validity_row(self.act_calls - 1, stats))
@@ -239,4 +268,6 @@ class CEMPlanner:
             return np.zeros(4, dtype=np.float32)
         self.last_predictions = best_prediction.cpu().numpy()
         self.mean = torch.cat([best_sequence[1:], best_sequence[-1:]], 0)
+        if picked:
+            self.fallback_reasons["best_mean"] += 1
         return best_sequence[0].cpu().numpy()
```

## Acceptance (self-check before you finish; paste the output)
1. `git diff --stat` lists exactly the 4 files above; `git status --porcelain` shows no new files.
2. `python3 -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]" dreamnav/config.py dreamnav/planner.py dreamnav/evaluate.py dreamnav/cli.py`
   exits 0 (syntax only; torch is not available, do not import the package).
3. `grep -n "best_mean\|fallback_action\|pick" dreamnav/planner.py` — paste the output.
4. Paste `git diff` for dreamnav/planner.py in full.
