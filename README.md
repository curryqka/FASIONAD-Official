# FASIONAD

**English** | [简体中文](README_CN.md)

[Project page](https://curryqka.github.io/FASIONAD-Official/) · [FASIONAD (ICRA 2026)](https://doi.org/10.1109/ICRA57385.2026.11696634) · [FASIONAD (arXiv 2411.18013)](https://arxiv.org/abs/2411.18013) · [FASIONAD++ (arXiv 2503.08162)](https://arxiv.org/abs/2503.08162)

FASIONAD is a fast and slow planner for autonomous driving. A fast end-to-end
network plans every frame. A vision–language model (VLM), the slow system, is
consulted only when the fast plan has a low reward or a high uncertainty. Its
answer is fed back to the planner as a planning state and a high-level action.

![Framework](assets/framework.png)

## Status

This repository is a cleaned-up version of our research code for the nuScenes
open-loop experiments, built on [GenAD](https://github.com/wzzheng/GenAD).
Please read this section before you use it.

- **The numbers in the papers have not been reproduced with this version.** We
  corrected several errors in the research code and have not retrained the model
  since. No trained weights are released.
- **What was tested:** the unit tests, and a forward, backward and inference
  pass of the whole detector for all three configurations. These ran on the CPU
  with random inputs, and with the compiled mmdet3d operators replaced by stubs.
  Training on nuScenes, GPU runs and the VLM query against a live server were
  not tested.
- The paper does not give every constant. Values that we chose are listed under
  [Differences from the papers](#differences-from-the-papers).

| Part | Included |
|:--|:--|
| Fast system: candidate trajectories, reward prediction and selection (on GenAD) | Yes |
| Laplace uncertainty and the fast/slow switch | Yes |
| Information bottleneck and high-level action guidance | Yes |
| Visual and BEV prompts, planning-oriented questions, VLM query tool | Yes, offline |
| VLM fine-tuning and reward-guided VLM training | No |
| FASIONAD on VAD-Base | No |
| Closed-loop code for Bench2Drive and Town05 Short | No |
| Trained weights and VLM annotations | No |

The Bench2Drive code is left out because it modifies
[Bench2DriveZoo](https://github.com/Thinklab-SJTU/Bench2DriveZoo), whose license
(CC BY-NC-ND 4.0) does not allow modified versions to be shared.

## Results reported in the papers

Open-loop planning on the nuScenes validation set (ICRA 2026, Table I).
\* uses ego status as input. The FPS of FASIONAD was measured on one RTX 4090.

| Method | L2 1s | L2 2s | L2 3s | L2 avg (m) | Col. 1s | Col. 2s | Col. 3s | Col. avg (%) | FPS |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| VAD-Base | 0.54 | 1.15 | 1.98 | 1.22 | 0.04 | 0.39 | 1.17 | 0.53 | 3.6 |
| FASIONAD w/ VAD-Base | 0.41 | 0.95 | 1.62 | 0.99 | 0.03 | 0.15 | 0.62 | 0.27 | 3.2 |
| GenAD | 0.25 | 0.68 | 1.30 | 0.74 | 0.05 | 0.17 | 0.53 | 0.25 | 6.7 |
| **FASIONAD w/ GenAD** | **0.19** | **0.62** | **1.25** | **0.69** | **0.02** | **0.09** | **0.44** | **0.18** | 5.8 |
| **FASIONAD\* w/ GenAD** | 0.13 | 0.26 | 0.45 | 0.28 | 0.05 | 0.08 | 0.15 | 0.09 | 5.8 |

The other tables are on the [project page](https://curryqka.github.io/FASIONAD-Official/).

## Installation

The versions follow GenAD: Python 3.8, PyTorch 1.9.1, mmcv-full 1.4.0,
mmdet 2.14.0, mmdet3d 0.17.1.

```shell
conda create -n fasionad python=3.8 -y
conda activate fasionad
pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html

git clone https://github.com/curryqka/FASIONAD-Official.git
cd FASIONAD-Official
pip install -r requirements.txt

git clone -b v0.17.1 https://github.com/open-mmlab/mmdetection3d.git ../mmdetection3d
(cd ../mmdetection3d && python setup.py develop)

mkdir -p ckpts
wget -P ckpts https://download.pytorch.org/models/resnet50-19c8e357.pth
```

Run the tests with `python -m pytest tests`. `tests/test_model.py` needs the
complete environment; the other tests need PyTorch, NumPy, Pillow and
pyquaternion only.

## Data

Download nuScenes v1.0 (trainval and test) and the CAN bus expansion from
[nuscenes.org](https://www.nuscenes.org/download):

```
FASIONAD-Official
├── ckpts/resnet50-19c8e357.pth
└── data
    ├── can_bus/
    └── nuscenes/
        ├── maps/  samples/  sweeps/
        └── v1.0-trainval/  v1.0-test/
```

```shell
python tools/data_converter/vad_nuscenes_converter.py nuscenes \
    --root-path ./data/nuscenes --out-dir ./data/nuscenes \
    --extra-tag vad_nuscenes --version v1.0 --canbus ./data
```

This writes `vad_nuscenes_infos_temporal_{train,val}.pkl`.

## Training and evaluation

### 1. Fast system

```shell
bash tools/dist_train.sh projects/configs/FASIONAD/fasionad_fast.py 8

CUDA_VISIBLE_DEVICES=0 python tools/test.py \
    projects/configs/FASIONAD/fasionad_fast.py work_dirs/fasionad_fast/latest.pth \
    --launcher none --eval bbox --out outputs/fast_val.pkl
```

The evaluation prints the L2 error, the collision rate and, as
`slow_needed_rate`, the share of samples for which the switch asks for the slow
system. It also writes `test/fasionad_fast/<time>/pts_bbox/results_nusc.pkl`,
which the next step reads. The GenAD baseline uses
`projects/configs/GenAD/GenAD_config.py` in the same way.

### 2. Feedback of the slow system

Run the fast system on the training split too. Give the map annotations their
own file, otherwise the file of the validation split is used:

```shell
CUDA_VISIBLE_DEVICES=0 python tools/test.py \
    projects/configs/FASIONAD/fasionad_fast.py work_dirs/fasionad_fast/latest.pth \
    --launcher none --format-only --cfg-options \
    data.test.ann_file=data/nuscenes/vad_nuscenes_infos_temporal_train.pkl \
    data.test.map_ann_file=data/nuscenes/nuscenes_map_anns_train.json
```

Then create the prompts and ask a VLM. Any server with the OpenAI
chat-completions API works. Repeat both commands with `val` for the validation
split.

```shell
python tools/planning_qa/export_prompts.py \
    --results test/fasionad_fast/<time>/pts_bbox/results_nusc.pkl \
    --infos data/nuscenes/vad_nuscenes_infos_temporal_train.pkl \
    --out-dir data/planning_prompts/train

export OPENAI_API_KEY=...    # never write keys into the code
export OPENAI_BASE_URL=http://localhost:8000/v1
python tools/planning_qa/query_vlm.py \
    --prompt-dir data/planning_prompts/train \
    --out data/planning_feedback/train.jsonl --model <model name>
```

With a hosted API the front-view images of nuScenes leave your machine. Check
the terms of the dataset and of the provider first. The file format is described
in [`feedback.py`](projects/mmdet3d_plugin/FASIONAD/feedback.py).

### 3. Joint training and the switch

```shell
bash tools/dist_train.sh projects/configs/FASIONAD/fasionad_joint.py 8

CUDA_VISIBLE_DEVICES=0 python tools/test.py \
    projects/configs/FASIONAD/fasionad_joint.py work_dirs/fasionad_joint/latest.pth \
    --launcher none --eval bbox --out outputs/joint_val.pkl
python tools/planning_qa/calibrate_switch.py outputs/joint_val.pkl --slow-rate 0.0874
```

The last command prints the two thresholds for a target share of slow-system
calls. Put them into the test command:

```shell
    --cfg-options model.pts_bbox_head.reward_thr=<value> \
                  model.pts_bbox_head.uncertainty_thr=<value>
```

`model.pts_bbox_head.switch_mode` can be `auto`, `fast` (never use the feedback)
or `slow` (use it for every annotated sample). Thresholds should be chosen on
data that is not used for the final evaluation.

## Code structure

```
projects/mmdet3d_plugin/FASIONAD/
├── fasionad.py                    detector
├── fasionad_head.py               planning head: fast plan, switch, refinement
├── pipeline.py, feedback.py       loading of the VLM feedback
└── modules/
    ├── reward.py                  candidates, predicted reward, reward label
    ├── uncertainty.py             Laplace uncertainty and the switch
    ├── information_bottleneck.py  planning-state feedback
    └── action_guidance.py         high-level action feedback
tools/planning_qa/                 prompts, VLM query, threshold calibration
```

The rest is GenAD. Its head has one new method, `decode_ego`, and the detector
passes the feedback through. With random inputs the GenAD configuration gives
the outputs of the original code up to floating-point rounding.

## Differences from the papers

This section compares the code with the ICRA 2026 paper and the two arXiv papers.

Errors in the research code that are corrected here:

- The reward label was a cost, yet the candidate with the largest value was
  selected, and all candidates of a scene shared one label. The label is now a
  negative cost, computed for each candidate.
- The reward treated per-step offsets as positions and used a step of 0.1 s.
  nuScenes uses 0.5 s.
- The information bottleneck was created inside the forward pass, so it was
  never trained, and its loss was not used.
- The action encoder was a randomly initialised text transformer. It is now a
  learnable embedding with cross-attention, as in FASIONAD++.
- The VLM annotations were stored but not read during training.
- The uncertainty was a likelihood, which is high when the candidates agree. It
  is now the negative log-likelihood.

Values that the papers do not give and that we chose:

- the switch thresholds (calibrate them, see above) and the Laplace scale (1.0);
- the weights inside each reward group, the collision distance scale, the energy
  coefficients and the overall reward scale. The group weights 2, 1, 1, 1 are
  from the paper. Its travel-time term has no formula and is not implemented;
- the number of candidates per command (6) and the bottleneck size (64).

The FASIONAD paper sets its loss balance factors to 1. Here the reward loss has
weight 0.2 and the KL loss 0.001; both are set in the configuration files.

## Citation

```bibtex
@inproceedings{luo2026fasionad,
  title={FASIONAD: Adaptive Uncertainty-Gated Fast--Slow Fusion Framework for Safe Autonomous Driving},
  author={Luo, Ziang and Jiang, Sicong and Qian, Kangan and Huang, Zilin and Zhu, Tianze and Jiao, Siwen and Miao, Jinyu and Fu, Zheng and Zhong, Yang and Wang, Yunlong and Ye, Hao and Yang, Mengmeng and Jiang, Kun and Yang, Diange},
  booktitle={2026 IEEE International Conference on Robotics and Automation (ICRA)},
  pages={2330--2337},
  year={2026},
  doi={10.1109/ICRA57385.2026.11696634}
}

@article{qian2024fasionad,
  title={FASIONAD: FAst and Slow FusION Thinking Systems for Human-Like Autonomous Driving with Adaptive Feedback},
  author={Qian, Kangan and Ma, Zhikun and He, Yangfan and Luo, Ziang and Shi, Tianyu and Zhu, Tianze and Li, Jiayin and Wang, Jianhui and Chen, Ziyu and He, Xiao and Shi, Yining and Fu, Zheng and Jiao, Xinyu and Jiang, Kun and Yang, Diange and Matsumaru, Takafumi},
  journal={arXiv preprint arXiv:2411.18013},
  year={2024}
}

@article{qian2025fasionadpp,
  title={FASIONAD++: Integrating High-Level Instruction and Information Bottleneck in FASt-Slow fusION Systems for Enhanced Safety in Autonomous Driving with Adaptive Feedback},
  author={Qian, Kangan and Luo, Ziang and Jiang, Sicong and Huang, Zilin and Miao, Jinyu and Ma, Zhikun and Zhu, Tianze and Li, Jiayin and He, Yangfan and Fu, Zheng and Shi, Yining and Wang, Boyue and Lin, Hezhe and Chen, Ziyu and Yu, Jiangbo and Jiao, Xinyu and Yang, Mengmeng and Jiang, Kun and Yang, Diange},
  journal={arXiv preprint arXiv:2503.08162},
  year={2025}
}
```

## Acknowledgements and license

The code is based on [GenAD](https://github.com/wzzheng/GenAD), which builds on
[VAD](https://github.com/hustvl/VAD),
[BEVFormer](https://github.com/fundamentalvision/BEVFormer) and
[mmdetection3d](https://github.com/open-mmlab/mmdetection3d). We thank their
authors.

Released under the [Apache License 2.0](LICENSE), like GenAD. nuScenes and any
VLM you use have their own terms.
