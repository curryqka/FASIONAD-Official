"""Forward, loss, backward and test of the whole detector on random inputs.

Runs on the CPU with a small BEV grid and small images. It needs the complete
environment (mmdet3d) and is skipped without it. It checks that the parts fit
together, not that the model performs well.
"""
import copy

import numpy as np
import pytest
import torch

pytest.importorskip('mmdet3d')

from mmcv import Config  # noqa: E402
from mmdet3d.core.bbox import LiDARInstance3DBoxes  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from shapely.geometry import LineString  # noqa: E402

from conftest import ROOT  # noqa: E402

BEV, HEIGHT, WIDTH, T = 20, 64, 96, 6


def build(name, **head):
    import projects.mmdet3d_plugin  # noqa: F401
    cfg = Config.fromfile(str(ROOT / f'projects/configs/{name}.py'))
    model = cfg.model
    model.pretrained = None
    model.pts_bbox_head.update(bev_h=BEV, bev_w=BEV, **head)
    model.pts_bbox_head.positional_encoding.update(
        row_num_embed=BEV, col_num_embed=BEV)
    torch.manual_seed(0)
    model = build_model(model, test_cfg=cfg.get('test_cfg'))
    # As in tools/train.py. Some parameters of the transformer are allocated
    # without a value before this call.
    model.init_weights()
    return model


def image_meta():
    intrinsic = np.array([[50.0, 0, WIDTH / 2, 0], [0, 50, HEIGHT / 2, 0],
                          [0, 0, 1, 0], [0, 0, 0, 1]])
    lidar2img = []
    for yaw in np.arange(6) * np.pi / 3:
        c, s = np.cos(yaw), np.sin(yaw)
        lidar2cam = np.array([[c, s, 0, 0], [0, 0, -1, 0], [-s, c, 0, 0],
                              [0, 0, 0, 1]])
        lidar2img.append(intrinsic @ lidar2cam)
    return dict(
        can_bus=np.zeros(18), lidar2img=lidar2img, scene_token='scene',
        img_shape=[(HEIGHT, WIDTH, 3)] * 6,
        box_type_3d=LiDARInstance3DBoxes)


def sample():
    """Two vehicles, a pedestrian, one lane divider and a straight plan."""
    boxes = torch.zeros(3, 9)
    boxes[:, :3] = torch.tensor([[3., 10, -1], [-4, 5, -1], [6, -8, -1]])
    boxes[:, 3:6] = torch.tensor([[1.9, 4.5, 1.6], [2, 5, 2], [.6, .6, 1.7]])
    attr = torch.zeros(3, 34)
    attr[:, 1:12:2] = 0.5  # forward offsets
    attr[:, 12:18] = 1  # valid steps
    attr[:, 27] = torch.tensor([20., 20, 5])
    plan = torch.zeros(1, 1, T, 2)
    plan[..., 1] = 2.0
    return dict(
        boxes=LiDARInstance3DBoxes(boxes, box_dim=9),
        labels=torch.tensor([0, 1, 8]), attr=attr, plan=plan,
        command=torch.tensor([[[[0., 0, 1]]]]))


def train_inputs():
    from projects.mmdet3d_plugin.datasets.nuscenes_vad_dataset import \
        LiDARInstanceLines
    data = sample()
    lines = LiDARInstanceLines(
        [LineString([(-2, -25), (-2, 25)])], fixed_num=20,
        patch_size=(60.0, 30.0))
    metas = {i: image_meta() for i in range(2)}
    return dict(
        img=torch.randn(1, 2, 6, 3, HEIGHT, WIDTH), img_metas=[metas],
        gt_bboxes_3d=[data['boxes']], gt_labels_3d=[data['labels']],
        map_gt_bboxes_3d=[lines], map_gt_labels_3d=[torch.tensor([0])],
        ego_his_trajs=torch.zeros(1, 1, 2, 2), ego_fut_trajs=data['plan'],
        ego_fut_masks=torch.ones(1, 1, 1, T), ego_fut_cmd=data['command'],
        ego_lcf_feat=torch.zeros(1, 1, 1, 9), gt_attr_labels=[data['attr']])


def test_inputs():
    data = sample()
    return dict(
        img=[torch.randn(1, 6, 3, HEIGHT, WIDTH)], img_metas=[[image_meta()]],
        gt_bboxes_3d=[[data['boxes']]], gt_labels_3d=[[data['labels']]],
        ego_his_trajs=[torch.zeros(1, 1, 2, 2)], ego_fut_trajs=[data['plan']],
        ego_fut_cmd=[data['command']], ego_lcf_feat=[torch.zeros(1, 1, 1, 9)],
        gt_attr_labels=[[data['attr']]], fut_valid_flag=[[True]])


test_inputs.__test__ = False


def feedback_inputs(valid=1.0):
    return dict(
        planning_state=torch.tensor([[1., 0, 1, 0, 0, 1, 0, 1, 1]]),
        meta_action=torch.tensor([[4, 1]]),
        feedback_valid=torch.tensor([[valid]]))


def as_test(feedback):
    return {key: [value] for key, value in feedback.items()}


@pytest.mark.parametrize('name, with_feedback', [
    ('GenAD/GenAD_config', False),
    ('FASIONAD/fasionad_fast', False),
    ('FASIONAD/fasionad_joint', True),
])
def test_train(name, with_feedback):
    model = build(name).train()
    inputs = train_inputs()
    if with_feedback:
        inputs.update(feedback_inputs())
    losses = model(return_loss=True, **inputs)
    assert all(torch.isfinite(value).all() for value in losses.values())
    assert ('loss_reward' in losses) == ('FASIONAD' in name)
    assert ('loss_planning_state' in losses) == with_feedback
    sum(value for key, value in losses.items() if 'loss' in key).backward()

    head = model.pts_bbox_head
    if 'FASIONAD' in name:
        for part in ('traj_branch', 'reward_branch'):
            for param in getattr(head.planning_head, part).parameters():
                assert param.grad.abs().sum() > 0
    if with_feedback:
        for param in head.information_bottleneck.decoder.parameters():
            assert param.grad.abs().sum() > 0
        # These start at zero, so their gradient shows that they are connected.
        for layer in (head.information_bottleneck.to_tokens,
                      head.action_guidance.attn.out_proj):
            assert layer.weight.grad.abs().sum() > 0


def test_invalid_feedback_gives_no_feedback_loss():
    model = build('FASIONAD/fasionad_joint').train()
    losses = model(return_loss=True, **train_inputs(), **feedback_inputs(0.0))
    assert losses['loss_planning_state'].item() == 0
    assert losses['loss_bottleneck_kl'].item() == 0


def test_inference_and_switch():
    model = build('FASIONAD/fasionad_joint').eval()
    head = model.pts_bbox_head
    # Make the feedback visible: untrained guidance changes nothing.
    torch.nn.init.normal_(head.action_guidance.attn.out_proj.weight)
    inputs = test_inputs()

    def run(mode, reward_thr=-1e6, feedback=None):
        head.switch_mode, head.reward_thr = mode, reward_thr
        model.prev_frame_info['scene_token'] = None
        torch.manual_seed(0)
        with torch.no_grad():
            result = model(return_loss=False, **copy.deepcopy(inputs),
                           **as_test(feedback or feedback_inputs()))[0]
        return result['pts_bbox'], result['metric_results']

    fast, metrics = run('fast')
    assert fast['ego_fut_preds'].shape == (3, T, 2)
    assert np.isfinite(float(metrics['plan_L2_3s']))
    assert metrics['slow_used_rate'] == 0

    slow, metrics = run('slow')
    assert metrics['slow_used_rate'] == 1
    assert not torch.allclose(slow['ego_fut_preds'], fast['ego_fut_preds'])

    accepted, metrics = run('auto')
    assert metrics['slow_needed_rate'] == 0
    assert torch.equal(accepted['ego_fut_preds'], fast['ego_fut_preds'])

    rejected, metrics = run('auto', reward_thr=1e6)
    assert metrics['slow_needed_rate'] == metrics['slow_used_rate'] == 1
    assert torch.equal(rejected['ego_fut_preds'], slow['ego_fut_preds'])

    missing, metrics = run('auto', 1e6, feedback_inputs(0.0))
    assert metrics['slow_needed_rate'] == 1
    assert metrics['slow_used_rate'] == 0
    assert torch.equal(missing['ego_fut_preds'], fast['ego_fut_preds'])


@pytest.mark.parametrize('name', ['GenAD/GenAD_config',
                                  'FASIONAD/fasionad_fast'])
def test_inference_without_feedback(name):
    model = build(name).eval()
    with torch.no_grad():
        result = model(return_loss=False, **test_inputs())[0]
    assert result['pts_bbox']['ego_fut_preds'].shape == (3, T, 2)
    assert np.isfinite(float(result['metric_results']['plan_L2_3s']))
    if 'FASIONAD' in name:
        assert result['metric_results']['slow_used_rate'] == 0
