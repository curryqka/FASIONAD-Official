import torch
from mmcv.runner import force_fp32
from mmdet.models import HEADS
from mmdet.models.builder import build_loss

from projects.mmdet3d_plugin.GenAD.GenAD_head import GenADHead
from .modules import (HighLevelActionGuidance, InformationBottleneck,
                      MultiModalPlanningHead, TrajectoryReward,
                      best_candidate_index, gather_candidate,
                      laplace_uncertainty, needs_slow_system)


@HEADS.register_module()
class FASIONADHead(GenADHead):
    """GenAD head with candidate rewards and slow-system feedback.

    Fast system: predict several candidates per navigation command, score them
    with a reward and keep the best one. ``ego_fut_preds`` therefore has the
    same shape as in GenAD, and the planning losses and metrics of GenAD apply
    unchanged.

    Slow system: feedback from a VLM (``planning_state`` and ``meta_action``)
    refines the ego states, after which the trajectory is decoded again. During
    training the feedback is used wherever an annotation exists. During
    inference it is used only where the switch asks for it.

    Args:
        num_candidates (int): candidates per navigation command.
        reward_cfg (dict): arguments of :class:`TrajectoryReward`.
        loss_reward (dict): loss between predicted reward and reward label.
        use_feedback (bool): build the information bottleneck and the action
            guidance. ``False`` gives the pure fast system.
        num_planning_states (int): length of the planning-state vector.
        loss_state_weight (float): weight of the planning-state loss.
        loss_kl_weight (float): weight of the bottleneck KL loss.
        laplace_b (float): scale of the Laplace distribution.
        reward_thr (float): the fast system needs a reward above this value.
        uncertainty_thr (float): ... and an uncertainty below this value.
        switch_mode (str): 'auto' follows the thresholds, 'fast' never uses
            the feedback, 'slow' uses it for every annotated sample.
    """

    def __init__(self,
                 *args,
                 num_candidates=6,
                 reward_cfg=None,
                 loss_reward=dict(type='L1Loss', loss_weight=0.2),
                 use_feedback=False,
                 num_planning_states=9,
                 loss_state_weight=1.0,
                 loss_kl_weight=1e-3,
                 laplace_b=1.0,
                 reward_thr=float('-inf'),
                 uncertainty_thr=float('inf'),
                 switch_mode='auto',
                 **kwargs):
        if switch_mode not in ('auto', 'fast', 'slow'):
            raise ValueError(f'Unknown switch_mode: {switch_mode}')
        # GenADHead.__init__ calls _init_layers(), which needs these values.
        self.num_candidates = num_candidates
        self.use_feedback = use_feedback
        self.num_planning_states = num_planning_states
        super().__init__(*args, **kwargs)
        self.loss_state_weight = loss_state_weight
        self.loss_kl_weight = loss_kl_weight
        self.laplace_b = laplace_b
        self.reward_thr = reward_thr
        self.uncertainty_thr = uncertainty_thr
        self.switch_mode = switch_mode
        self.reward_label = TrajectoryReward(**(reward_cfg or {}))
        self.loss_reward = build_loss(loss_reward)

    def _init_layers(self):
        super()._init_layers()
        # Replaced by the multi-modal planning head.
        del self.ego_fut_decoder
        token_dims = self.embed_dims * 2
        state_dims = token_dims * 2 if self.with_cur else token_dims
        self.planning_head = MultiModalPlanningHead(
            state_dims,
            num_cmd=self.ego_fut_mode,
            num_candidates=self.num_candidates,
            num_reg_fcs=self.num_reg_fcs)
        if self.use_feedback:
            self.information_bottleneck = InformationBottleneck(
                token_dims, state_dims, num_states=self.num_planning_states)
            self.action_guidance = HighLevelActionGuidance(state_dims)

    def _plan(self, ego_states, agent_states):
        candidates, reward = self.planning_head(ego_states, agent_states)
        index = best_candidate_index(reward)
        return dict(
            ego_fut_preds=gather_candidate(candidates, index),
            ego_fut_candidates=candidates,
            candidate_reward=reward,
            reward=gather_candidate(reward, index).mean(dim=-1),
            uncertainty=laplace_uncertainty(reward, self.laplace_b))

    def decode_ego(self, ego_states, agent_states, current_states, feedback):
        """Decode the ego plan. Called by :meth:`GenADHead.forward`.

        Args:
            ego_states (Tensor): [T, B, 1, C]
            agent_states (Tensor): [T, B, A * F, C]
            current_states (Tensor): [B, A * F + 1, C / 2] instance tokens
            feedback (dict | None): ``planning_state`` [B, S], ``meta_action``
                [B, 2] and ``valid`` [B]
        """
        plan = self._plan(ego_states, agent_states)
        use_slow = torch.zeros_like(plan['reward'], dtype=torch.bool)
        if not self.training:
            plan['needs_slow'] = needs_slow_system(
                plan['reward'], plan['uncertainty'], self.reward_thr,
                self.uncertainty_thr)
        if not self.use_feedback or feedback is None:
            plan['use_slow'] = use_slow
            return plan

        bottleneck = self.information_bottleneck(current_states)
        valid = feedback['valid'].bool().unsqueeze(1).expand_as(use_slow)
        if self.training or self.switch_mode == 'slow':
            use_slow = valid
        elif self.switch_mode == 'auto':
            use_slow = valid & plan['needs_slow']

        guided = self.action_guidance(ego_states, feedback['meta_action'])
        guided = guided + bottleneck['update']
        refined = self._plan(guided, agent_states)
        for key, value in refined.items():
            mask = use_slow.view(*use_slow.shape, *([1] * (value.dim() - 2)))
            plan[key] = torch.where(mask, value, plan[key])
        plan['use_slow'] = use_slow
        if self.training:
            plan['bottleneck'] = bottleneck
        return plan

    def get_bboxes(self, preds_dicts, img_metas, rescale=False):
        """Decode boxes with the motion modes sorted by confidence, so that
        mode 0 of an exported trajectory is the most likely one."""
        trajs = preds_dicts['all_traj_preds']
        scores = preds_dicts['all_traj_cls_scores']
        order = scores.argsort(dim=-1, descending=True)
        modes = trajs.view(*scores.shape, -1)
        modes = modes.gather(-2, order.unsqueeze(-1).expand_as(modes))
        preds_dicts = dict(preds_dicts, all_traj_preds=modes.flatten(-2))
        return super().get_bboxes(preds_dicts, img_metas, rescale=rescale)

    @force_fp32(apply_to=('preds_dicts'))
    def loss(self,
             gt_bboxes_list,
             gt_labels_list,
             map_gt_bboxes_list,
             map_gt_labels_list,
             preds_dicts,
             ego_fut_gt,
             ego_fut_masks,
             ego_fut_cmd,
             gt_attr_labels,
             feedback=None,
             **kwargs):
        loss_dict = super().loss(gt_bboxes_list, gt_labels_list,
                                 map_gt_bboxes_list, map_gt_labels_list,
                                 preds_dicts, ego_fut_gt, ego_fut_masks,
                                 ego_fut_cmd, gt_attr_labels, **kwargs)

        traj_preds = preds_dicts['all_traj_preds'][-1]
        batch, num_agent = traj_preds.shape[:2]
        agent_fut = traj_preds.view(batch, num_agent, self.fut_mode,
                                    self.fut_ts, 2)
        mode_scores = preds_dicts['all_traj_cls_scores'][-1].view(
            batch, num_agent, self.fut_mode)
        agent_scores = preds_dicts['all_cls_scores'][-1].sigmoid()
        candidates = preds_dicts['ego_fut_candidates']
        label = self.reward_label(
            candidates.flatten(1, 2), ego_fut_gt.squeeze(1),
            preds_dicts['all_bbox_preds'][-1][..., 0:2], agent_fut,
            agent_scores.max(dim=-1)[0], mode_scores)
        reward = preds_dicts['candidate_reward']
        # Only the given command has an expert trajectory.
        cmd = ego_fut_cmd.squeeze(1).squeeze(1)
        mask = ego_fut_masks.squeeze(1).squeeze(1)
        weight = cmd[:, :, None, None] * mask[:, None, None, :]
        weight = weight.expand_as(reward)
        loss_dict['loss_reward'] = self.loss_reward(
            reward,
            label.view_as(reward),
            weight,
            avg_factor=weight.sum().clamp(min=1))

        if 'bottleneck' in preds_dicts:
            loss_state, loss_kl = self.information_bottleneck.loss(
                preds_dicts['bottleneck'], feedback['planning_state'],
                feedback['valid'])
            loss_dict['loss_planning_state'] = \
                self.loss_state_weight * loss_state
            loss_dict['loss_bottleneck_kl'] = self.loss_kl_weight * loss_kl
        return loss_dict
