"""Turn predictions of the fast system into prompts for the VLM.

For every sample this writes the front-view image with the planned trajectory
drawn on it (visual prompt) and one line in ``prompts.jsonl`` that contains the
image name, the navigation command and a textual scene description in bird's
eye view (BEV prompt).
"""
import argparse
import json
import os
import pickle

import numpy as np
from PIL import Image, ImageDraw
from pyquaternion import Quaternion

COMMANDS = ('turn right', 'turn left', 'go straight')


def plan_from_result(plan_result):
    """Return the command index and the planned positions [T, 2]."""
    preds, cmd = (np.asarray(value) for value in plan_result)
    cmd_idx = int(cmd.reshape(-1).argmax())
    return cmd_idx, preds[cmd_idx].cumsum(axis=0)


def project_to_image(points, cam_info):
    """Project LiDAR points [N, 3] to pixels [N, 2] and depths [N]."""
    rotation = np.asarray(cam_info['sensor2lidar_rotation'])
    translation = np.asarray(cam_info['sensor2lidar_translation'])
    in_cam = (points - translation) @ rotation
    pixels = in_cam @ np.asarray(cam_info['cam_intrinsic']).T
    depth = pixels[:, 2]
    return pixels[:, :2] / np.maximum(depth, 1e-5)[:, None], depth


def draw_plan(image, plan, cam_info, ground_z, width=12):
    """Draw the plan as a red line on the ground of the front view."""
    points = np.concatenate([np.zeros((1, 2)), plan])
    steps = np.arange(len(points))
    dense = np.linspace(0, len(points) - 1, 20 * (len(points) - 1) + 1)
    points = np.stack([np.interp(dense, steps, points[:, i]) for i in (0, 1)]
                      + [np.full(len(dense), ground_z)], axis=1)
    pixels, depth = project_to_image(points, cam_info)
    pixels = [tuple(pixel) for pixel, d in zip(pixels, depth) if d > 1.0]
    if len(pixels) > 1:
        ImageDraw.Draw(image).line(pixels, fill=(255, 0, 0), width=width,
                                   joint='curve')
    return image


def agents_in_lidar(annos, info, score_thr=0.4, x_range=15.0, y_range=30.0):
    """Move detections from the global to the LiDAR frame and filter them."""
    ego2global = Quaternion(info['ego2global_rotation']).rotation_matrix
    lidar2ego = Quaternion(info['lidar2ego_rotation']).rotation_matrix
    rotation = ego2global @ lidar2ego
    agents = []
    for anno in annos:
        if anno['detection_score'] < score_thr:
            continue
        center = np.asarray(anno['translation'])
        center = (center - info['ego2global_translation']) @ ego2global
        center = (center - info['lidar2ego_translation']) @ lidar2ego
        if abs(center[0]) > x_range or abs(center[1]) > y_range:
            continue
        heading = rotation.T @ Quaternion(anno['rotation']).rotation_matrix
        # Trajectories are stored as per-step offsets in the LiDAR frame, with
        # the most likely mode first.
        future = np.asarray(anno['fut_traj']).reshape(-1, 6, 2)[0]
        agents.append(dict(
            name=anno['detection_name'],
            center=center[:2],
            size=anno['size'][:2],
            yaw=float(np.arctan2(heading[1, 0], heading[0, 0])),
            future=center[:2] + future.cumsum(axis=0)))
    return agents


def _points(points):
    return ', '.join(f'({x:.2f}, {y:.2f})' for x, y in points)


def bev_prompt(ego_lcf_feat, plan, agents):
    """Describe the scene in text."""
    vx, vy, ax, ay = (float(value) for value in ego_lcf_feat[:4])
    lines = [
        "You are an intelligent vehicle navigating in a bird's eye view (BEV) "
        'environment.',
        'Your position is at the origin (0, 0). The x axis points to the '
        'right and the y axis points forward. All positions are in metres.',
        '',
        'Ego vehicle information:',
        f'Velocity: {np.hypot(vx, vy):.2f} m/s',
        f'Acceleration: {np.hypot(ax, ay):.2f} m/s^2',
        f'Planned trajectory (0.5 s per step): [{_points(plan)}]',
        '',
        'Surrounding agents:',
    ]
    for i, agent in enumerate(agents, 1):
        lines += [
            f'Agent {i}: {agent["name"]}',
            f'Position: ({agent["center"][0]:.2f}, {agent["center"][1]:.2f})',
            f'Size (width, length): ({agent["size"][0]:.2f}, '
            f'{agent["size"][1]:.2f})',
            f'Orientation (radians): {agent["yaw"]:.2f}',
            f'Predicted trajectory: [{_points(agent["future"])}]',
        ]
    if not agents:
        lines.append('None')
    return '\n'.join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True,
                        help='results_nusc.pkl written by tools/test.py')
    parser.add_argument('--infos', required=True,
                        help='*_infos_temporal_*.pkl of the same split')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--interval', type=int, default=1,
                        help='export every n-th sample')
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.results, 'rb') as f:
        results = pickle.load(f)
    with open(args.infos, 'rb') as f:
        infos = pickle.load(f)['infos']
    os.makedirs(os.path.join(args.out_dir, 'images'), exist_ok=True)
    selected = [info for info in infos if info['token'] in results['results']]
    selected = selected[::args.interval]
    with open(os.path.join(args.out_dir, 'prompts.jsonl'), 'w') as f:
        for info in selected:
            token = info['token']
            cmd_idx, plan = plan_from_result(results['plan_results'][token])
            cam_info = info['cams']['CAM_FRONT']
            image = Image.open(cam_info['data_path']).convert('RGB')
            draw_plan(image, plan, cam_info,
                      ground_z=-info['lidar2ego_translation'][2])
            name = os.path.join('images', f'{token}.jpg')
            image.save(os.path.join(args.out_dir, name), quality=90)
            agents = agents_in_lidar(results['results'][token], info)
            f.write(json.dumps(dict(
                token=token,
                image=name,
                command=COMMANDS[cmd_idx],
                bev_prompt=bev_prompt(info['gt_ego_lcf_feat'], plan,
                                      agents))) + '\n')
    print(f'Exported {len(selected)} samples to {args.out_dir}')


if __name__ == '__main__':
    main()
