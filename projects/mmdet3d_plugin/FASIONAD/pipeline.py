import numpy as np
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import to_tensor

from .feedback import PLANNING_STATES, load_feedback
from .modules import encode_meta_action


@PIPELINES.register_module()
class LoadPlanningFeedback:
    """Attach the VLM feedback of a sample.

    Adds ``planning_state`` [S], ``meta_action`` [2] and ``feedback_valid``
    [1]. Samples without an annotation get zeros and ``feedback_valid=0``.

    Args:
        feedback_file (str): JSON Lines file written by
            ``tools/planning_qa/query_vlm.py``.
    """

    def __init__(self, feedback_file):
        self.feedback_file = feedback_file
        self.records = load_feedback(feedback_file)

    def __call__(self, results):
        record = self.records.get(results['sample_idx'])
        state = np.zeros(len(PLANNING_STATES), dtype=np.float32)
        action = np.zeros(2, dtype=np.int64)
        if record is not None:
            state[:] = record['planning_state']
            action[:] = encode_meta_action(record['speed_action'],
                                           record['direction_action'])
        valid = np.array([record is not None], dtype=np.float32)
        for key, value in (('planning_state', state), ('meta_action', action),
                           ('feedback_valid', valid)):
            results[key] = DC(to_tensor(value), stack=True, pad_dims=None)
        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}'
                f'(feedback_file={self.feedback_file!r}, '
                f'annotated={len(self.records)})')
