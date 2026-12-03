"""CEM-MPC over learned observations, never simulator lookahead."""
import numpy as np
import torch

from .config import MPCConfig
from .model import collision_probability


TERMS = ("nonfinite", "goal_jump", "speed", "lidar_low", "lidar_high")


def validity_columns(members):
    """Column names of one validity.csv row after "episode", "layout_id" (phase 11 stage D0)."""
    columns = ["step", "n_any", "n_two", "n_all"]
    for m in range(members):
        columns += [f"m{m}_valid"] + [f"m{m}_{term}" for term in TERMS] + [f"m{m}_hover_valid", f"m{m}_hover_fail_k"]
    return columns


def validity_row(step, stats):
    """One validity.csv row (without episode/layout_id) from the per-iteration dicts CEMPlanner._rollout appended."""
    row = {"step": step, "n_any": sum(s["n_any"] for s in stats), "n_two": sum(s["n_two"] for s in stats),
           "n_all": sum(s["n_all"] for s in stats)}
    for m in range(len(stats[0]["members"])):
        row[f"m{m}_valid"] = sum(s["member_valid"][m] for s in stats)
        for term in TERMS:
            row[f"m{m}_{term}"] = sum(s["members"][m][term] for s in stats)
        row[f"m{m}_hover_valid"] = int(stats[0]["members"][m]["hover_fail_k"] < 0)
        row[f"m{m}_hover_fail_k"] = stats[0]["members"][m]["hover_fail_k"]
    return row


class CEMPlanner:
    def __init__(self, model, env_config, config=None, seed=0, calibration=None, risk_threshold=None,
                 disagreement_weight=0.0):
        if isinstance(model, (list, tuple)):
            self.models = [m.eval() for m in model]
        else:
            self.models = [model.eval()]
        members = len(self.models)
        if calibration is None:
            calibration = [(1.0, 0.0)] * members
        elif len(calibration) != members:
            raise ValueError(f"calibration must give one (a, b) pair per member: expected {members}, got {len(calibration)}")
        self.calibration = calibration
        self.model = self.models[0]
        self.env_config = env_config
        self.config = config or MPCConfig()
        self.risk_threshold = self.config.risk_threshold if risk_threshold is None else risk_threshold
        self.disagreement_weight = disagreement_weight
        quorum = self.config.valid_quorum
        if quorum is not None:
            if members < 2:
                raise ValueError("valid_quorum needs two or more members (--world checkpoints).")
            if quorum > members:
                raise ValueError(f"valid_quorum {quorum} exceeds the {members} members.")
            if disagreement_weight != 0:
                raise ValueError("valid_quorum cannot be combined with a nonzero disagreement_weight.")
        if self.config.fallback_action == "best-mean" and disagreement_weight != 0:
            raise ValueError("fallback_action 'best-mean' cannot be combined with a nonzero disagreement_weight.")
        self.validity_rows = None
        self.device = next(self.model.parameters()).device
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.reset()

    @property
    def hidden(self):
        return self.hiddens[0]

    def reset(self):
        self.hiddens = [None] * len(self.models)
        self.mean = torch.zeros(self.config.horizon, 4, device=self.device)
        self.previous_action = torch.zeros(4, device=self.device)
        self.last_predictions = None
        self.fallbacks = 0
        self.fallback_reasons = {"non_finite_observation": 0, "no_valid_candidate": 0, "risk_above_threshold": 0}
        if self.config.valid_quorum is not None:
            self.fallback_reasons["quorum_rescue"] = 0
        if self.config.fallback_action == "best-mean":
            self.fallback_reasons["best_mean"] = 0
        self.act_calls = 0

    @torch.inference_mode()
    def observe_transition(self, observation, action, goal_changed=False):
        if goal_changed:
            self.hiddens = [None] * len(self.models)
            self.mean.zero_()
        else:
            obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)[None]
            act = torch.as_tensor(action, dtype=torch.float32, device=self.device)[None]
            for i, member in enumerate(self.models):
                _, _, self.hiddens[i] = member.step(obs, act, self.hiddens[i])
        self.previous_action = torch.as_tensor(action, dtype=torch.float32, device=self.device)

    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon, stats=None, finite_out=None):
        obs = observation[None].expand(n, -1)
        hidden = model.expand_hidden(hidden, n, horizon)
        score = torch.zeros(n, device=self.device)
        valid = torch.ones(n, dtype=torch.bool, device=self.device)
        all_finite = torch.ones(n, dtype=torch.bool, device=self.device)
        survival = torch.ones(n, device=self.device)
        previous = self.previous_action[None].expand(n, -1)
        predictions, risks = [], []
        cfg = self.env_config
        collision_weight = cfg.collision_weight if self.config.collision_weight is None else self.config.collision_weight
        if stats is not None:
            stats.update({term: 0 for term in TERMS})
            stats["hover_fail_k"] = -1
        for k in range(horizon):
            prediction, logits, hidden = model.step(obs, actions[:, k], hidden)
            risk = collision_probability(logits, a, b)
            finite = torch.isfinite(prediction).all(-1) & torch.isfinite(risk)
            # Reject implausible forecasts that could inflate the score.
            plausible = ((prediction[:, 41:44] - obs[:, 41:44]).norm(dim=-1) < .6)
            plausible &= (prediction[:, 32:35].norm(dim=-1) < 4)
            plausible &= (prediction[:, :32].min(-1).values > -.25)
            plausible &= (prediction[:, :32].max(-1).values < cfg.lidar_range + .5)
            if stats is not None:
                # Phase 11 D0: attribute each candidate's first failing step to the terms that fail there.
                newly = valid & ~(finite & plausible)
                failing = {"nonfinite": ~finite,
                           "goal_jump": ~((prediction[:, 41:44] - obs[:, 41:44]).norm(dim=-1) < .6),
                           "speed": ~(prediction[:, 32:35].norm(dim=-1) < 4),
                           "lidar_low": ~(prediction[:, :32].min(-1).values > -.25),
                           "lidar_high": ~(prediction[:, :32].max(-1).values < cfg.lidar_range + .5)}
                for term in TERMS:
                    stats[term] += int((newly & failing[term]).sum())
                if stats["hover_fail_k"] < 0 and bool(newly[1]):
                    stats["hover_fail_k"] = k
            valid &= finite & plausible
            all_finite &= finite
            prediction = torch.nan_to_num(prediction)
            risk = torch.nan_to_num(risk, nan=1.)
            progress = obs[:, 41:44].norm(dim=-1) - prediction[:, 41:44].norm(dim=-1)
            clearance = (cfg.clearance_distance - prediction[:, :32].min(-1).values).clamp_min(0)
            smoothness = (actions[:, k] - previous).square().sum(-1)
            reward = (cfg.progress_weight * progress - collision_weight * risk
                      - cfg.smoothness_weight * smoothness - cfg.clearance_weight * clearance - cfg.time_cost)
            score += self.config.discount ** k * survival * reward
            # Stop scoring progress after arrival or collision.
            arrived = prediction[:, 41:44].norm(dim=-1) < cfg.goal_radius
            score += self.config.discount ** k * survival * cfg.goal_bonus * arrived
            survival *= (1 - risk) * (~arrived)
            predictions.append(prediction)
            risks.append(risk)
            obs, previous = prediction, actions[:, k]
        if finite_out is not None:
            finite_out.append(all_finite)
        return score, valid, predictions, risks

    @torch.inference_mode()
    def _rollout(self, observation, actions, quorum=None, stats=None, pick=None):
        n, horizon, _ = actions.shape
        scores, valids, predictions, risks = [], [], [], []
        member_stats, finites = [], []
        for model, hidden, (a, b) in zip(self.models, self.hiddens, self.calibration):
            one = None if stats is None else {}
            score, valid, member_predictions, member_risks = self._member_rollout(
                model, hidden, a, b, observation, actions, n, horizon, stats=one,
                finite_out=None if pick is None else finites)
            scores.append(score)
            valids.append(valid)
            predictions.append(torch.stack(member_predictions, 1))
            risks.append(torch.stack(member_risks, 1))
            member_stats.append(one)
        if quorum is None or quorum >= len(self.models):
            score = torch.stack(scores).mean(0)
            if self.disagreement_weight != 0 and len(self.models) > 1:
                ranges = [p[..., :32] for p in predictions]
                score = score - self.disagreement_weight * torch.stack(ranges).std(0, unbiased=False).mean((1, 2))
            valid = valids[0]
            for member_valid in valids[1:]:
                valid = valid & member_valid
        else:
            # Phase 11 tier: valid under at least `quorum` members; score = mean over the members that accept.
            # torch.where, never score * valid: a rejected member's score can be +-inf or NaN.
            stacked = torch.stack(valids)
            count = stacked.sum(0)
            valid = count >= quorum
            masked = torch.where(stacked, torch.stack(scores), torch.zeros((), device=self.device))
            score = masked.sum(0) / count.clamp_min(1)
        if pick is not None:
            # Phase 11 comparator pool: plain member-mean score, plausibility ignored, but only candidates whose
            # forecasts and risks are finite under every member and whose first action is not all zero.
            # torch.where, never a product: a masked score can be +-inf or NaN.
            plain = torch.stack(scores).mean(0)
            keep = torch.stack(finites).all(0) & torch.isfinite(plain) & (actions[:, 0] != 0).any(-1)
            pick.append(torch.where(keep, plain, torch.full_like(plain, -torch.inf)))
        score[~valid] = -torch.inf
        if stats is not None:
            counts = torch.stack(valids).sum(0)
            stats.append({"n_any": int((counts >= 1).sum()), "n_two": int((counts >= 2).sum()),
                          "n_all": int((counts == len(valids)).sum()),
                          "member_valid": [int(v.sum()) for v in valids], "members": member_stats})
        return score, predictions[0], torch.stack(risks).mean(0)

    def _search(self, obs, quorum=None, stats=None, pick=None):
        cfg = self.config
        mean = self.mean.clone()
        std = torch.full_like(mean, .6)
        best_score = -float("inf")
        best_sequence = best_prediction = best_risk = None
        for _ in range(cfg.iterations):
            noise = torch.randn((cfg.candidates, cfg.horizon, 4), generator=self.generator, device=self.device)
            actions = (mean + std * noise).clamp(-1, 1)
            actions[0] = mean.clamp(-1, 1)
            actions[1].zero_()  # Include a hover candidate.
            pool = None if pick is None else []
            if quorum is None and stats is None and pool is None:
                scores, predictions, risks = self._rollout(obs, actions)
            else:
                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum, stats=stats, pick=pool)
            if pool is not None:
                finite_count = int(torch.isfinite(pool[0]).sum())
                if finite_count > 0:
                    pick_ids = pool[0].topk(min(cfg.elites, finite_count)).indices
                    top = int(pick_ids[0])
                    if float(pool[0][top]) > pick.get("score", -float("inf")):
                        pick.update(score=float(pool[0][top]), sequence=actions[top].clone(),
                                    prediction=predictions[pick_ids[:8]].clone(), risk=float(risks[top, 0]))
            valid_count = int(torch.isfinite(scores).sum())
            if valid_count == 0:
                continue
            elite_ids = scores.topk(min(cfg.elites, valid_count)).indices
            elites = actions[elite_ids]
            mean = elites.mean(0)
            std = elites.std(0, unbiased=False).clamp_min(cfg.min_std)
            winner = int(elite_ids[0])
            if float(scores[winner]) > best_score:
                best_score = float(scores[winner])
                best_sequence = actions[winner].clone()
                best_prediction = predictions[elite_ids[:8]].clone()
                best_risk = float(risks[winner, 0])
        return best_sequence, best_prediction, best_risk

    @torch.inference_mode()
    def act(self, observation):
        self.act_calls += 1
        if not np.isfinite(observation).all():
            self.fallbacks += 1
            self.fallback_reasons["non_finite_observation"] += 1
            self.last_predictions = None
            return np.zeros(4, dtype=np.float32)
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        stats = None if self.validity_rows is None else []
        pick = {} if self.config.fallback_action == "best-mean" else None
        best_sequence, best_prediction, best_risk = self._search(obs, stats=stats, pick=pick)
        quorum = self.config.valid_quorum
        if best_sequence is None and quorum is not None and quorum < len(self.models):
            best_sequence, best_prediction, best_risk = self._search(obs, quorum=quorum)
            if best_sequence is not None:
                self.fallback_reasons["quorum_rescue"] += 1
        picked = best_sequence is None and bool(pick)
        if picked:
            best_sequence, best_prediction, best_risk = pick["sequence"], pick["prediction"], pick["risk"]
        if best_sequence is None:
            if stats is not None:
                self.validity_rows.append(validity_row(self.act_calls - 1, stats))
            self.fallbacks += 1
            self.fallback_reasons["no_valid_candidate"] += 1
            self.last_predictions = None
            self.mean.zero_()
            return np.zeros(4, dtype=np.float32)
        if best_risk > self.risk_threshold:
            self.fallbacks += 1
            self.fallback_reasons["risk_above_threshold"] += 1
            self.last_predictions = None
            self.mean.zero_()
            return np.zeros(4, dtype=np.float32)
        self.last_predictions = best_prediction.cpu().numpy()
        self.mean = torch.cat([best_sequence[1:], best_sequence[-1:]], 0)
        if picked:
            self.fallback_reasons["best_mean"] += 1
        return best_sequence[0].cpu().numpy()
