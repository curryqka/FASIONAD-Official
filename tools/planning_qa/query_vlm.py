"""Ask a VLM about the exported prompts and write a feedback file.

Works with every server that offers the OpenAI chat-completions API. The key
and the address are read from ``OPENAI_API_KEY`` and ``OPENAI_BASE_URL``; do
not write them into this file. Finished samples are skipped, so an interrupted
run can be started again with the same command.
"""
import argparse
import base64
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

SCENE_QUESTION = """\
Describe the scene in the image in detail, including:
- Weather conditions (sunny, rainy, snowy, etc.)
- Time of day (morning, afternoon, evening, night)
- Traffic conditions (heavy traffic, light traffic, etc.)
- Road conditions (wet, dry, icy, etc.)
- Traffic signs and signals (traffic light, stop sign, speed limit, etc.)
- Key objects and their behaviour (vehicles, pedestrians, cyclists, etc.)
- Any other relevant details (construction zones, road closures, etc.)
"""

# Field in the feedback file -> wording used in the question and the answer.
STATE_LABELS = {
    'traffic_light': 'Traffic light present',
    'red_light': 'Red light',
    'intersection': 'Intersection present',
    'pedestrian_crossing': 'Pedestrian crossing present',
    'obstacle': 'Obstacle present',
    'vehicles_of_interest': 'Vehicles of interest present',
    'lane_violation': 'Lane violation',
    'smoothness': 'Smooth trajectory',
    'safety': 'Safe trajectory',
}

PLANNING_QUESTION = """\
The red line in the image is the planned trajectory of the ego vehicle.

Scene description:
{scene}

BEV description:
{bev_prompt}

The navigation command is: {command}. Follow it unless safety or traffic rules
(for example a red light or a possible collision) require something else.

Judge the scene and the planned trajectory, then recommend a high-level action.
Answer in exactly this format, with 0 for no and 1 for yes:

{states}
**Speed action:** one of keep, stop, accelerate, decelerate
**Direction action:** one of left, right, straight
**Justification:** one or two sentences
"""


def build_planning_question(scene, bev_prompt, command):
    states = '\n'.join(f'- {label}: 0 or 1' for label in STATE_LABELS.values())
    return PLANNING_QUESTION.format(
        scene=scene.strip(), bev_prompt=bev_prompt, command=command,
        states=states)


def parse_answer(answer):
    """Extract the structured fields; the state is ``None`` if incomplete."""
    state = []
    for label in STATE_LABELS.values():
        match = re.search(rf'{re.escape(label)}\W*([01])\b', answer, re.I)
        if match is None:
            state = None
            break
        state.append(int(match.group(1)))

    def field(name, pattern):
        match = re.search(rf'{name}\W*({pattern})', answer, re.I)
        return match.group(1).strip() if match else 'unknown'

    return dict(
        planning_state=state,
        speed_action=field('Speed action', r'[a-z]+').lower(),
        direction_action=field('Direction action', r'[a-z]+').lower(),
        justification=field('Justification', r'\w.*'))


def ask(client, model, image_url, question):
    response = client.chat.completions.create(
        model=model,
        messages=[{
            'role': 'user',
            'content': [
                {'type': 'text', 'text': question},
                {'type': 'image_url', 'image_url': {'url': image_url}},
            ],
        }],
        temperature=0,
        max_tokens=512)
    return response.choices[0].message.content


def annotate(client, model, prompt_dir, prompt):
    with open(os.path.join(prompt_dir, prompt['image']), 'rb') as f:
        data = base64.b64encode(f.read()).decode()
    image_url = f'data:image/jpeg;base64,{data}'
    scene = ask(client, model, image_url, SCENE_QUESTION)
    question = build_planning_question(scene, prompt['bev_prompt'],
                                       prompt['command'])
    answer = ask(client, model, image_url, question)
    return dict(token=prompt['token'], **parse_answer(answer), scene=scene,
                answer=answer)


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompt-dir', required=True,
                        help='output directory of export_prompts.py')
    parser.add_argument('--out', required=True, help='feedback file (.jsonl)')
    parser.add_argument('--model', required=True,
                        help='model name on the server, e.g. InternVL2-26B')
    parser.add_argument('--workers', type=int, default=4)
    return parser.parse_args()


def main():
    from openai import OpenAI

    args = parse_args()
    client = OpenAI()
    prompts = read_jsonl(os.path.join(args.prompt_dir, 'prompts.jsonl'))
    done = set()
    if os.path.exists(args.out):
        done = {record['token'] for record in read_jsonl(args.out)}
    prompts = [prompt for prompt in prompts if prompt['token'] not in done]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    unparsed = 0
    with ThreadPoolExecutor(args.workers) as pool, \
            open(args.out, 'a', encoding='utf-8') as f:
        for record in pool.map(
                lambda p: annotate(client, args.model, args.prompt_dir, p),
                prompts):
            unparsed += record['planning_state'] is None
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            f.flush()
    print(f'{len(prompts)} new answers, {unparsed} could not be parsed')


if __name__ == '__main__':
    main()
