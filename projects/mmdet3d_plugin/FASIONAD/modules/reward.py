"""Candidate trajectories, their predicted reward, and the reward label.

Shapes: B batch, M navigation commands, K candidates per command,
T future steps, A agents. Trajectories follow the GenAD/VAD convention: each
step stores the offset from the previous step in the LiDAR frame, where x
points to the right and y points forward.
"""
import torch
import torch.nn as nn


class MultiModalPlanningHead(nn.Module):
    """Predict M x K candidate offsets and one reward per candidate and step.

    The ego state of every future step attends to the agent states of the same
    step. Both outputs are decoded from the attended feature.
    """

    def __init__(self,
                 embed_dims,
                 num_cmd=3,
                 num_candidates=6,
                 num_heads=8,
                 num_reg_fcs=2):
        super().__init__()
        self.num_cmd = num_cmd
        self.num_candidates = num_candidates
        num_out = num_cmd * num_candidates
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=0.0)
        self.norm = nn.LayerNorm(embed_dims)

        layers = []
        for _ in range(num_reg_fcs):
            layers += [nn.Linear(embed_dims, embed_dims), nn.ReLU()]
        layers.append(nn.Linear(embed_dims, num_out * 2))
        self.traj_branch = nn.Sequential(*layers)
        self.reward_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims // 2), nn.ReLU(),
            nn.Linear(embed_dims // 2, num_out))

    def forward(self, ego_states, agent_states):
        """
        Args:
            ego_states (Tensor): [T, B, 1, C]
            agent_states (Tensor): [T, B, A, C]
        Returns:
            candidates (Tensor): [B, M, K, T, 2]
            reward (Tensor): [B, M, K, T], higher is better
        """
        fut_ts, bs = ego_states.shape[:2]
        # nn.MultiheadAttention expects [sequence, batch, channel]. Steps are
        # independent, so they are folded into the batch dimension.
        query = ego_states.flatten(0, 1).transpose(0, 1)
        key = agent_states.flatten(0, 1).transpose(0, 1)
        attended = self.attn(query, key, key, need_weights=False)[0]
        feat = self.norm(query + attended).squeeze(0)

        shape = (fut_ts, bs, self.num_cmd, self.num_candidates)
        candidates = self.traj_branch(feat).view(*shape, 2)
        reward = self.reward_branch(feat).view(*shape)
        return candidates.permute(1, 2, 3, 0, 4), reward.permute(1, 2, 3, 0)


class TrajectoryReward(nn.Module):
    """Reward label for candidate trajectories: the negative weighted cost.

    The four groups follow the reward model in the FASIONAD paper:

    * safety: collision ``exp(-d / sigma)``, distance to the expert position,
      heading deviation ``1 - cos``;
    * comfort: lateral, longitudinal and centripetal acceleration;
    * efficiency: squared deviation from the expert speed;
    * economic: energy proxy ``k_v * speed + k_a * |acceleration|``.

    The group weights (2, 1, 1, 1) are the ones given in the paper. The weights
    inside a group, ``sigma_coll``, ``k_v`` and ``k_a`` are not published and
    are set here to plain defaults. The paper also mentions a travel-time term
    without a formula, which is not implemented.
    """

    def __init__(self,
                 dt=0.5,
                 sigma_coll=1.0,
                 w_safety=2.0,
                 w_comfort=1.0,
                 w_efficiency=1.0,
                 w_economic=1.0,
                 k_v=0.1,
                 k_a=0.1,
                 scale=0.1,
                 min_speed=0.5,
                 agent_thresh=0.5):
        super().__init__()
        self.dt = dt
        self.sigma_coll = sigma_coll
        self.w_safety = w_safety
        self.w_comfort = w_comfort
        self.w_efficiency = w_efficiency
        self.w_economic = w_economic
        self.k_v = k_v
        self.k_a = k_a
        self.scale = scale
        self.min_speed = min_speed
        self.agent_thresh = agent_thresh

    @torch.no_grad()
    def forward(self,
                candidates,
                ego_gt,
                agent_centers,
                agent_fut,
                agent_scores,
                agent_mode_scores):
        """
        Args:
            candidates (Tensor): [B, N, T, 2] ego offsets
            ego_gt (Tensor): [B, T, 2] expert offsets
            agent_centers (Tensor): [B, A, 2] agent centers in metres
            agent_fut (Tensor): [B, A, F, T, 2] agent offsets for F modes
            agent_scores (Tensor): [B, A] detection confidence
            agent_mode_scores (Tensor): [B, A, F] motion mode confidence
        Returns:
            Tensor: [B, N, T] reward label, higher is better
        """
        cost = self.w_safety * self.safety_cost(
            candidates, ego_gt, agent_centers, agent_fut, agent_scores,
            agent_mode_scores)
        velocity = candidates / self.dt
        speed = velocity.norm(dim=-1)
        acc = self._acceleration(velocity)
        cost = cost + self.w_comfort * self.comfort_cost(velocity, speed, acc)
        gt_speed = ego_gt.norm(dim=-1).unsqueeze(1) / self.dt
        cost = cost + self.w_efficiency * (speed - gt_speed)**2
        cost = cost + self.w_economic * (
            self.k_v * speed + self.k_a * acc.norm(dim=-1))
        return -self.scale * cost

    def safety_cost(self, candidates, ego_gt, agent_centers, agent_fut,
                    agent_scores, agent_mode_scores):
        ego_pos = candidates.cumsum(dim=-2)
        gt_pos = ego_gt.cumsum(dim=-2).unsqueeze(1)

        num_steps = agent_fut.shape[-2]
        mode = agent_mode_scores.argmax(dim=-1)
        index = mode[..., None, None, None].expand(-1, -1, 1, num_steps, 2)
        agent_pos = agent_fut.gather(2, index).squeeze(2).cumsum(dim=-2)
        agent_pos = agent_pos + agent_centers.unsqueeze(2)
        # [B, N, 1, T, 2] - [B, 1, A, T, 2] -> [B, N, A, T]
        dist = (ego_pos.unsqueeze(2) - agent_pos.unsqueeze(1)).norm(dim=-1)
        ignored = (agent_scores < self.agent_thresh)[:, None, :, None]
        dist = dist.masked_fill(ignored, float('inf'))
        collision = torch.exp(-dist.min(dim=2)[0] / self.sigma_coll)

        distance = (ego_pos - gt_pos).norm(dim=-1)

        heading = torch.atan2(candidates[..., 1], candidates[..., 0])
        gt_heading = torch.atan2(ego_gt[..., 1], ego_gt[..., 0]).unsqueeze(1)
        # The heading of a (nearly) stationary vehicle is undefined.
        min_step = self.min_speed * self.dt
        moving = (candidates.norm(dim=-1) > min_step) & \
            (ego_gt.norm(dim=-1).unsqueeze(1) > min_step)
        deviation = (1 - torch.cos(heading - gt_heading)) * moving.float()
        return collision + distance + deviation

    def comfort_cost(self, velocity, speed, acc):
        lateral = acc[..., 0].abs()
        longitudinal = acc[..., 1].abs()
        # |v x a| / |v| is the component of the acceleration normal to motion.
        cross = velocity[..., 0] * acc[..., 1] - velocity[..., 1] * acc[..., 0]
        centripetal = cross.abs() / speed.clamp(min=self.min_speed)
        return lateral + longitudinal + centripetal

    def _acceleration(self, velocity):
        """Finite difference; the first step has no predecessor and gets 0."""
        acc = torch.zeros_like(velocity)
        acc[..., 1:, :] = (velocity[..., 1:, :] - velocity[..., :-1, :]) / \
            self.dt
        return acc


def best_candidate_index(reward):
    """Index of the candidate with the highest mean reward: [B, M, K, T] ->
    [B, M]."""
    return reward.mean(dim=-1).argmax(dim=-1)


def gather_candidate(values, index):
    """Pick candidate ``index`` [B, M] from ``values`` [B, M, K, ...]."""
    index = index.view(*index.shape, *([1] * (values.dim() - 2)))
    index = index.expand(-1, -1, 1, *values.shape[3:])
    return values.gather(2, index).squeeze(2)
