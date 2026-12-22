import json

import numpy as np
import pytest


def answer_text(query, bits, speed='decelerate', direction='straight'):
    states = '\n'.join(
        f'- {label}: {bit}'
        for label, bit in zip(query.STATE_LABELS.values(), bits))
    return (f'{states}\n**Speed action:** {speed}\n'
            f'**Direction action:** {direction}\n'
            '**Justification:** A pedestrian is crossing.')


def test_state_names_match(feedback, tool):
    assert tuple(tool('query_vlm').STATE_LABELS) == feedback.PLANNING_STATES


def test_parse_answer(tool):
    query = tool('query_vlm')
    bits = [1, 0, 1, 1, 0, 1, 0, 1, 1]
    record = query.parse_answer(answer_text(query, bits))
    assert record == dict(
        planning_state=bits,
        speed_action='decelerate',
        direction_action='straight',
        justification='A pedestrian is crossing.')


def test_parse_incomplete_answer(tool):
    record = tool('query_vlm').parse_answer('Sorry, I cannot help.')
    assert record['planning_state'] is None
    assert record['speed_action'] == 'unknown'


def test_question_contains_all_inputs(tool):
    question = tool('query_vlm').build_planning_question(
        'A wet road.', 'Agent 1: car', 'turn left')
    for text in ('A wet road.', 'Agent 1: car', 'turn left', 'Red light'):
        assert text in question


def test_answers_can_be_loaded(feedback, tool, tmp_path):
    query = tool('query_vlm')
    bits = [0, 0, 0, 0, 1, 1, 0, 1, 0]
    path = tmp_path / 'train.jsonl'
    lines = [
        dict(token='a', **query.parse_answer(answer_text(query, bits))),
        dict(token='b', **query.parse_answer('no answer')),
    ]
    path.write_text('\n'.join(json.dumps(line) for line in lines) + '\n')
    records = feedback.load_feedback(str(path))
    assert list(records) == ['a']
    assert records['a']['planning_state'] == bits


def test_bad_feedback_is_rejected(feedback, tmp_path):
    path = tmp_path / 'bad.jsonl'
    path.write_text(json.dumps(dict(token='a', planning_state=[1, 2])))
    with pytest.raises(ValueError, match='bad.jsonl:1'):
        feedback.load_feedback(str(path))


@pytest.mark.parametrize('rate', [0.0874, 0.3])
def test_calibration_reaches_the_target(tool, rate):
    rng = np.random.RandomState(0)
    reward, uncertainty = rng.randn(2, 5000)
    reward_thr, uncertainty_thr, reached = tool('calibrate_switch').calibrate(
        reward, uncertainty, rate)
    slow = (reward <= reward_thr) | (uncertainty >= uncertainty_thr)
    assert slow.mean() == pytest.approx(reached)
    assert reached <= rate
    assert reached == pytest.approx(rate, abs=0.005)


# The remaining tests need Pillow and pyquaternion.

CAM_FRONT = dict(
    # The camera looks along +y of the LiDAR frame, with image y pointing down.
    sensor2lidar_rotation=np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),
    sensor2lidar_translation=np.zeros(3),
    cam_intrinsic=np.array([[800.0, 0, 800], [0, 800, 450], [0, 0, 1]]))


@pytest.fixture
def export(tool):
    pytest.importorskip('PIL')
    pytest.importorskip('pyquaternion')
    return tool('export_prompts')


def test_plan_from_result(export):
    preds = np.zeros((3, 6, 2))
    preds[2, :, 1] = 2.0
    cmd = np.array([[[0, 0, 1]]])
    index, plan = export.plan_from_result([preds, cmd])
    assert export.COMMANDS[index] == 'go straight'
    assert plan[-1].tolist() == [0.0, 12.0]


def test_projection(export):
    pixels, depth = export.project_to_image(
        np.array([[0.0, 10.0, 0.0], [1.0, 10.0, -2.0]]), CAM_FRONT)
    assert np.allclose(depth, 10)
    assert np.allclose(pixels, [[800, 450], [880, 610]])


def test_draw_plan(export):
    from PIL import Image
    image = Image.new('RGB', (1600, 900))
    plan = np.stack([np.zeros(6), 3.0 * np.arange(1, 7)], axis=1)
    export.draw_plan(image, plan, CAM_FRONT, ground_z=-1.8)
    red = np.asarray(image)[..., 0] > 0
    rows, columns = np.nonzero(red)
    assert len(rows) > 0
    assert rows.min() > 450  # below the horizon
    assert abs(columns.mean() - 800) < 5


def test_agents_and_prompt(export):
    identity = [1.0, 0, 0, 0]
    info = dict(
        ego2global_rotation=identity,
        ego2global_translation=[100.0, 200.0, 0.0],
        lidar2ego_rotation=identity,
        lidar2ego_translation=[1.0, 0.0, 1.8])
    future = np.zeros((6, 6, 2))
    future[0, :, 1] = 1.0
    anno = dict(
        detection_name='car', detection_score=0.8, size=[1.9, 4.5, 1.6],
        translation=[103.0, 210.0, 0.0], rotation=identity,
        fut_traj=future.reshape(-1))
    annos = [anno, dict(anno, detection_score=0.1),
             dict(anno, translation=[200.0, 210.0, 0.0])]
    result = export.agents_in_lidar(annos, info)
    assert len(result) == 1
    assert np.allclose(result[0]['center'], [2, 10])
    assert np.allclose(result[0]['future'][-1], [2, 16])
    text = export.bev_prompt([3.0, 4.0, 0, 0], np.zeros((6, 2)), result)
    assert 'Velocity: 5.00 m/s' in text
    assert 'Position: (2.00, 10.00)' in text
    assert 'None' in export.bev_prompt([0] * 4, np.zeros((6, 2)), [])
