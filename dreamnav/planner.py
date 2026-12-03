"""CEM-MPC over learned observations, never simulator lookahead."""
import numpy as np
import torch

from .config import MPCConfig
from .model import collision_probability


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

    def _member_rollout(self, model, hidden, a, b, observation, actions, n, horizon):
        obs = observation[None].expand(n, -1)
        hidden = model.expand_hidden(hidden, n, horizon)
        score = torch.zeros(n, device=self.device)
        valid = torch.ones(n, dtype=torch.bool, device=self.device)
        survival = torch.ones(n, device=self.device)
        previous = self.previous_action[None].expand(n, -1)
        predictions, risks = [], []
        cfg = self.env_config
        collision_weight = cfg.collision_weight if self.config.collision_weight is None else self.config.collision_weight
        for k in range(horizon):
            prediction, logits, hidden = model.step(obs, actions[:, k], hidden)
            risk = collision_probability(logits, a, b)
            finite = torch.isfinite(prediction).all(-1) & torch.isfinite(risk)
            # Reject implausible forecasts that could inflate the score.
            plausible = ((prediction[:, 41:44] - obs[:, 41:44]).norm(dim=-1) < .6)
            plausible &= (prediction[:, 32:35].norm(dim=-1) < 4)
            plausible &= (prediction[:, :32].min(-1).values > -.25)
            plausible &= (prediction[:, :32].max(-1).values < cfg.lidar_range + .5)
            valid &= finite & plausible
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
        return score, valid, predictions, risks

    @torch.inference_mode()
    def _rollout(self, observation, actions, quorum=None):
        n, horizon, _ = actions.shape
        scores, valids, predictions, risks = [], [], [], []
        for model, hidden, (a, b) in zip(self.models, self.hiddens, self.calibration):
            score, valid, member_predictions, member_risks = self._member_rollout(
                model, hidden, a, b, observation, actions, n, horizon)
            scores.append(score)
            valids.append(valid)
            predictions.append(torch.stack(member_predictions, 1))
            risks.append(torch.stack(member_risks, 1))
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
        score[~valid] = -torch.inf
        return score, predictions[0], torch.stack(risks).mean(0)

    def _search(self, obs, quorum=None):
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
            if quorum is None:
                scores, predictions, risks = self._rollout(obs, actions)
            else:
                scores, predictions, risks = self._rollout(obs, actions, quorum=quorum)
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
        if not np.isfinite(observation).all():
            self.fallbacks += 1
            self.fallback_reasons["non_finite_observation"] += 1
            self.last_predictions = None
            return np.zeros(4, dtype=np.float32)
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        best_sequence, best_prediction, best_risk = self._search(obs)
        quorum = self.config.valid_quorum
        if best_sequence is None and quorum is not None and quorum < len(self.models):
            best_sequence, best_prediction, best_risk = self._search(obs, quorum=quorum)
            if best_sequence is not None:
                self.fallback_reasons["quorum_rescue"] += 1
        if best_sequence is None:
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
        return best_sequence[0].cpu().numpy()
