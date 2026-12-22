# Stage 1: train the fast system. GenAD plus candidate trajectories, a reward
# for each of them, and selection of the best one. No VLM is involved.
_base_ = ['../GenAD/GenAD_config.py']

total_epochs = 30

model = dict(
    type='FASIONAD',
    pts_bbox_head=dict(
        type='FASIONADHead',
        num_candidates=6,
        reward_cfg=dict(
            w_safety=2.0, w_comfort=1.0, w_efficiency=1.0, w_economic=1.0),
        loss_reward=dict(type='L1Loss', loss_weight=0.2),
        use_feedback=False))

runner = dict(max_epochs=total_epochs)
evaluation = dict(interval=total_epochs)
checkpoint_config = dict(max_keep_ckpts=5)
