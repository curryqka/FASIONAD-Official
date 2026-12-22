"""Vocabulary and file format shared by the VLM tools and the data pipeline.

A feedback file is JSON Lines. Every line describes one nuScenes sample::

    {"token": "<sample token>",
     "planning_state": [1, 0, 1, 0, 0, 1, 0, 1, 1],
     "speed_action": "decelerate", "direction_action": "straight"}

Other keys are allowed and ignored. A sample whose VLM answer could not be
parsed has ``"planning_state": null`` and is treated as not annotated.
"""
import json

PLANNING_STATES = ('traffic_light', 'red_light', 'intersection',
                   'pedestrian_crossing', 'obstacle', 'vehicles_of_interest',
                   'lane_violation', 'smoothness', 'safety')


def load_feedback(path):
    """Read a feedback file into ``{token: record}``, skipping samples without
    a usable answer."""
    records = {}
    with open(path, encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            state = record['planning_state']
            if state is None:
                continue
            if len(state) != len(PLANNING_STATES) or \
                    any(value not in (0, 1) for value in state):
                raise ValueError(f'{path}:{number}: bad planning_state')
            records[record['token']] = record
    return records
