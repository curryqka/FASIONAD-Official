# FASIONAD

[English](README.md) | **简体中文**

[项目网页](https://curryqka.github.io/FASIONAD-Official/?lang=zh) · [FASIONAD（ICRA 2026）](https://doi.org/10.1109/ICRA57385.2026.11696634) · [FASIONAD（arXiv 2411.18013）](https://arxiv.org/abs/2411.18013) · [FASIONAD++（arXiv 2503.08162）](https://arxiv.org/abs/2503.08162)

FASIONAD 是一个快慢结合的自动驾驶规划器。快系统是端到端网络，每一帧都做规划。慢系统是视觉语言模型（VLM），只在快系统的规划奖励偏低或不确定性偏高时才调用。慢系统的回答以规划状态和高层动作的形式反馈给规划器。

![框架图](assets/framework.png)

## 当前状态

本仓库由我们的研究代码整理而成，对应 nuScenes 开环实验，以 [GenAD](https://github.com/wzzheng/GenAD) 为基础。使用前请先读这一节。

- **这一版代码还没有复现论文中的数字。** 我们改正了研究代码中的几处错误，之后没有重新训练。目前不提供训练好的权重。
- **测试过的内容：** 单元测试，以及三个配置下整个检测器的前向、反向和推理。测试在 CPU 上用随机输入完成，mmdet3d 的编译算子用空壳代替。没有测试 nuScenes 上的训练、GPU 运行和对真实 VLM 服务的调用。
- 论文没有给出全部常数。由我们自行设定的值列在[与论文的差异](#与论文的差异)中。

| 内容 | 是否包含 |
|:--|:--|
| 快系统：候选轨迹、奖励预测与选择（基于 GenAD） | 包含 |
| 拉普拉斯不确定性与快慢切换 | 包含 |
| 信息瓶颈与高层动作引导 | 包含 |
| 视觉提示、BEV 提示、面向规划的问答、VLM 调用工具 | 包含，离线使用 |
| VLM 微调与奖励引导的 VLM 训练 | 不包含 |
| 基于 VAD-Base 的 FASIONAD | 不包含 |
| Bench2Drive 与 Town05 Short 闭环代码 | 不包含 |
| 训练好的权重与 VLM 标注 | 不包含 |

Bench2Drive 代码是在 [Bench2DriveZoo](https://github.com/Thinklab-SJTU/Bench2DriveZoo) 上修改的，后者的许可证（CC BY-NC-ND 4.0）不允许分享修改版，因此没有放出。

## 论文报告的结果

nuScenes 验证集开环规划（ICRA 2026 表 I）。\* 表示使用自车状态作为输入。
FASIONAD 的 FPS 在单张 RTX 4090 上测得。

| 方法 | L2 1s | L2 2s | L2 3s | L2 平均（m） | 碰撞 1s | 碰撞 2s | 碰撞 3s | 碰撞平均（%） | FPS |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| VAD-Base | 0.54 | 1.15 | 1.98 | 1.22 | 0.04 | 0.39 | 1.17 | 0.53 | 3.6 |
| FASIONAD w/ VAD-Base | 0.41 | 0.95 | 1.62 | 0.99 | 0.03 | 0.15 | 0.62 | 0.27 | 3.2 |
| GenAD | 0.25 | 0.68 | 1.30 | 0.74 | 0.05 | 0.17 | 0.53 | 0.25 | 6.7 |
| **FASIONAD w/ GenAD** | **0.19** | **0.62** | **1.25** | **0.69** | **0.02** | **0.09** | **0.44** | **0.18** | 5.8 |
| **FASIONAD\* w/ GenAD** | 0.13 | 0.26 | 0.45 | 0.28 | 0.05 | 0.08 | 0.15 | 0.09 | 5.8 |

其余表格见[项目网页](https://curryqka.github.io/FASIONAD-Official/?lang=zh)。

## 安装

版本与 GenAD 一致：Python 3.8、PyTorch 1.9.1、mmcv-full 1.4.0、mmdet 2.14.0、mmdet3d 0.17.1。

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

用 `python -m pytest tests` 运行测试。`tests/test_model.py` 需要完整环境，其余测试只需要 PyTorch、NumPy、Pillow 和 pyquaternion。

## 数据

从 [nuscenes.org](https://www.nuscenes.org/download) 下载 nuScenes v1.0（trainval 和 test）以及 CAN bus 扩展数据：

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

命令会生成 `vad_nuscenes_infos_temporal_{train,val}.pkl`。

## 训练与评测

### 1. 快系统

```shell
bash tools/dist_train.sh projects/configs/FASIONAD/fasionad_fast.py 8

CUDA_VISIBLE_DEVICES=0 python tools/test.py \
    projects/configs/FASIONAD/fasionad_fast.py work_dirs/fasionad_fast/latest.pth \
    --launcher none --eval bbox --out outputs/fast_val.pkl
```

评测会打印 L2 误差、碰撞率，以及需要慢系统的样本比例 `slow_needed_rate`。同时会写出下一步要读取的 `test/fasionad_fast/<时间>/pts_bbox/results_nusc.pkl`。GenAD 基线用同样的命令运行，配置为 `projects/configs/GenAD/GenAD_config.py`。

### 2. 慢系统反馈

快系统还要在训练集上跑一遍。地图标注要另外指定文件，否则会使用验证集的那一份：

```shell
CUDA_VISIBLE_DEVICES=0 python tools/test.py \
    projects/configs/FASIONAD/fasionad_fast.py work_dirs/fasionad_fast/latest.pth \
    --launcher none --format-only --cfg-options \
    data.test.ann_file=data/nuscenes/vad_nuscenes_infos_temporal_train.pkl \
    data.test.map_ann_file=data/nuscenes/nuscenes_map_anns_train.json
```

然后生成提示并询问 VLM，凡是提供 OpenAI chat-completions 接口的服务都可以使用。验证集把两条命令中的 `train` 换成 `val` 再执行一次。

```shell
python tools/planning_qa/export_prompts.py \
    --results test/fasionad_fast/<时间>/pts_bbox/results_nusc.pkl \
    --infos data/nuscenes/vad_nuscenes_infos_temporal_train.pkl \
    --out-dir data/planning_prompts/train

export OPENAI_API_KEY=...    # 不要把密钥写进代码
export OPENAI_BASE_URL=http://localhost:8000/v1
python tools/planning_qa/query_vlm.py \
    --prompt-dir data/planning_prompts/train \
    --out data/planning_feedback/train.jsonl --model <模型名>
```

使用在线接口时，nuScenes 的前视图像会离开本机，请先确认数据集和服务商的条款。反馈文件的格式见 [`feedback.py`](projects/mmdet3d_plugin/FASIONAD/feedback.py)。

### 3. 联合训练与快慢切换

```shell
bash tools/dist_train.sh projects/configs/FASIONAD/fasionad_joint.py 8

CUDA_VISIBLE_DEVICES=0 python tools/test.py \
    projects/configs/FASIONAD/fasionad_joint.py work_dirs/fasionad_joint/latest.pth \
    --launcher none --eval bbox --out outputs/joint_val.pkl
python tools/planning_qa/calibrate_switch.py outputs/joint_val.pkl --slow-rate 0.0874
```

最后一条命令按目标调用比例给出两个阈值，把它们加到评测命令中：

```shell
    --cfg-options model.pts_bbox_head.reward_thr=<值> \
                  model.pts_bbox_head.uncertainty_thr=<值>
```

`model.pts_bbox_head.switch_mode` 可以取 `auto`、`fast`（不使用反馈）或 `slow`（有标注的样本都使用反馈）。选择阈值所用的数据，应与最终评测的数据分开。

## 代码结构

```
projects/mmdet3d_plugin/FASIONAD/
├── fasionad.py                    检测器
├── fasionad_head.py               规划头：快系统规划、切换、修正
├── pipeline.py, feedback.py       读取 VLM 反馈
└── modules/
    ├── reward.py                  候选轨迹、奖励预测、奖励标签
    ├── uncertainty.py             拉普拉斯不确定性与切换
    ├── information_bottleneck.py  规划状态反馈
    └── action_guidance.py         高层动作反馈
tools/planning_qa/                 提示生成、VLM 调用、阈值标定
```

其余部分来自 GenAD。GenAD 的规划头新增了一个方法 `decode_ego`，检测器负责传递反馈。在随机输入下，GenAD 配置的输出与原代码一致，只有浮点舍入误差。

## 与论文的差异

本节对照 ICRA 2026 论文和两篇 arXiv 论文。

已改正的研究代码错误：

- 奖励标签实际是代价，选轨迹时却取最大值，而且同一场景的所有候选共用一个标签。现在的标签是负代价，并对每条候选分别计算。
- 计算奖励时把每步位移当成了位置，时间间隔用了 0.1 秒。nuScenes 的间隔是 0.5 秒。
- 信息瓶颈模块在前向过程中临时创建，因此从未被训练，它的损失也没有使用。
- 动作编码器是随机初始化的文本 Transformer。现在按 FASIONAD++ 改为可学习嵌入加交叉注意力。
- VLM 标注写进了数据，但训练时没有读取。
- 不确定性用的是似然，候选越一致数值越大。现在改为负对数似然。

论文没有给出、由我们设定的值：

- 切换阈值（需要标定，方法见上文）和拉普拉斯尺度（1.0）；
- 各组奖励内部的权重、碰撞距离尺度、能耗系数和奖励总缩放。四组权重 2、1、1、1 来自论文。论文提到的行程时间项没有公式，未实现；
- 每个导航指令的候选数（6）和信息瓶颈维度（64）。

FASIONAD 论文把损失平衡系数都设为 1。这里奖励损失的权重为 0.2，KL 损失为 0.001，均可在配置文件中修改。

## 引用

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

## 致谢与许可证

代码基于 [GenAD](https://github.com/wzzheng/GenAD)，GenAD 又建立在 [VAD](https://github.com/hustvl/VAD)、[BEVFormer](https://github.com/fundamentalvision/BEVFormer) 和 [mmdetection3d](https://github.com/open-mmlab/mmdetection3d) 之上。感谢这些项目的作者。

本仓库与 GenAD 一样采用 [Apache License 2.0](LICENSE)。nuScenes 数据和所用的 VLM 适用各自的条款。
