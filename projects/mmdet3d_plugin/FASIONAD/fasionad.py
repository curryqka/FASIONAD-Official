from mmdet.models import DETECTORS

from projects.mmdet3d_plugin.GenAD.GenAD import GenAD


def pack_feedback(planning_state, meta_action, feedback_valid):
    """Collect the slow-system fields; ``None`` if they were not loaded."""
    if planning_state is None:
        return None
    return dict(
        planning_state=planning_state.float(),
        meta_action=meta_action.long(),
        valid=feedback_valid.bool().view(-1))


@DETECTORS.register_module()
class FASIONAD(GenAD):
    """Fast and slow fusion planner on top of GenAD.

    The slow system is consumed offline: ``planning_state`` and
    ``meta_action`` are VLM answers stored in the annotation file by
    ``tools/planning_qa``.
    """

    def forward_train(self,
                      *args,
                      planning_state=None,
                      meta_action=None,
                      feedback_valid=None,
                      **kwargs):
        feedback = pack_feedback(planning_state, meta_action, feedback_valid)
        return super().forward_train(*args, feedback=feedback, **kwargs)

    def forward_test(self,
                     *args,
                     planning_state=None,
                     meta_action=None,
                     feedback_valid=None,
                     **kwargs):
        if planning_state is not None:
            # Unwrap the test-time-augmentation list.
            planning_state = planning_state[0]
            meta_action = meta_action[0]
            feedback_valid = feedback_valid[0]
        feedback = pack_feedback(planning_state, meta_action, feedback_valid)
        return super().forward_test(*args, feedback=feedback, **kwargs)

    def update_plan_result(self, outs, cmd_idx, bbox_result, metric_dict):
        """Keep what is needed to calibrate and report the switch."""
        for key in ('reward', 'uncertainty', 'needs_slow', 'use_slow'):
            bbox_result[key] = outs[key][0, cmd_idx].item()
        # Dataset.evaluate() averages every entry of metric_dict.
        metric_dict['slow_needed_rate'] = float(bbox_result['needs_slow'])
        metric_dict['slow_used_rate'] = float(bbox_result['use_slow'])
