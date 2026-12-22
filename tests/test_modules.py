import math

import pytest
import torch

B, M, K, T, A, F = 2, 3, 6, 6, 5, 6


def straight(speed, batch=1, num=1, dt=0.5):
    """Per-step offsets of a vehicle driving forward (+y) at ``speed`` m/s."""
    traj = torch.zeros(batch, num, T, 2)
    traj[..., 1] = speed * dt
    return traj


def agents(center, batch=1, score=0.9):
    """One stationary agent at ``center``."""
    return dict(
        agent_centers=torch.tensor(center).float().view(1, 1, 2).repeat(
            batch, 1, 1),
        agent_fut=torch.zeros(batch, 1, F, T, 2),
        agent_scores=torch.full((batch, 1), score),
        agent_mode_scores=torch.zeros(batch, 1, F))


def test_planning_head_shapes_and_gradients(core):
    head = core.MultiModalPlanningHead(32, num_cmd=M, num_candidates=K)
    candidates, reward = head(
        torch.randn(T, B, 1, 32), torch.randn(T, B, A, 32))
    assert candidates.shape == (B, M, K, T, 2)
    assert reward.shape == (B, M, K, T)
    (candidates.sum() + reward.sum()).backward()
    assert all(p.grad is not None for p in head.parameters())


def test_planning_head_keeps_samples_and_steps_apart(core):
    head = core.MultiModalPlanningHead(32, num_cmd=M, num_candidates=K).eval()
    ego, others = torch.randn(T, B, 1, 32), torch.randn(T, B, A, 32)
    before = head(ego, others)[0]
    ego[2, 1] += 1
    changed = (head(ego, others)[0] - before).abs().sum(dim=(1, 2, 4)) > 1e-6
    expected = torch.zeros(B, T, dtype=torch.bool)
    expected[1, 2] = True
    assert torch.equal(changed, expected)


def test_reward_prefers_the_expert(core):
    expert = straight(5.0)
    sideways = expert.clone()
    sideways[..., 0] = 1.0
    candidates = torch.cat([expert, straight(8.0), sideways], dim=1)
    reward = core.TrajectoryReward()(candidates, expert[:, 0],
                                     **agents([50.0, 50.0]))
    assert reward.shape == (1, 3, T)
    assert reward.mean(-1).argmax(-1).item() == 0


def test_reward_penalises_collision_with_confident_agents_only(core):
    expert = straight(4.0)
    label = core.TrajectoryReward()
    far = label(expert, expert[:, 0], **agents([50.0, 50.0]))
    # The ego vehicle is at y = 6 m after the third step.
    near = label(expert, expert[:, 0], **agents([0.0, 6.0]))
    ignored = label(expert, expert[:, 0], **agents([0.0, 6.0], score=0.1))
    assert (far - near)[0, 0].argmax().item() == 2
    assert torch.allclose(ignored, far, atol=1e-6)


def test_reward_reads_offsets_not_positions(core):
    """Constant offsets are constant speed and must cost no comfort."""
    velocity = straight(5.0) / 0.5
    label = core.TrajectoryReward()
    acc = label._acceleration(velocity)
    assert label.comfort_cost(velocity, velocity.norm(dim=-1),
                              acc).abs().max() == 0


def test_best_candidate(core):
    reward = torch.zeros(B, M, K, T)
    reward[0, 1, 4] = 1
    reward[1, 2, 3] = 1
    index = core.best_candidate_index(reward)
    assert index[0, 1] == 4 and index[1, 2] == 3
    values = torch.arange(B * M * K * T * 2).view(B, M, K, T, 2)
    picked = core.gather_candidate(values, index)
    assert picked.shape == (B, M, T, 2)
    assert torch.equal(picked[0, 1], values[0, 1, 4])
    assert torch.equal(picked[1, 2], values[1, 2, 3])


def test_uncertainty_grows_with_disagreement(core):
    agree = torch.ones(1, 1, K, T)
    disagree = agree.clone()
    disagree[:, :, ::2] = -1
    low = core.laplace_uncertainty(agree)
    high = core.laplace_uncertainty(disagree)
    assert low.item() == pytest.approx(math.log(2))
    assert high.item() == pytest.approx(math.log(2) + 1)
    with pytest.raises(ValueError):
        core.laplace_uncertainty(agree, b=0)


def test_switch_needs_both_conditions(core):
    reward = torch.tensor([[1.0, 1.0, -1.0, -1.0]])
    uncertainty = torch.tensor([[0.1, 0.9, 0.1, 0.9]])
    slow = core.needs_slow_system(reward, uncertainty, 0.0, 0.5)
    assert slow.tolist() == [[False, True, True, True]]


def test_bottleneck_starts_neutral_and_masks_invalid_samples(core):
    module = core.InformationBottleneck(16, 32)
    out = module(torch.randn(B, A, 16))
    assert out['update'].shape == (B, 1, 32)
    assert out['logits'].shape == (B, 9)
    assert out['update'].abs().max() == 0
    state = torch.randint(0, 2, (B, 9)).float()
    both = module.loss(out, state, torch.tensor([True, False]))
    state[1] = 1 - state[1]
    same = module.loss(out, state, torch.tensor([True, False]))
    assert all(torch.equal(x, y) for x, y in zip(both, same))
    none = module.loss(out, state, torch.tensor([False, False]))
    assert all(value.item() == 0 for value in none)


def test_bottleneck_learns_the_planning_state(core):
    torch.manual_seed(0)
    module = core.InformationBottleneck(16, 32)
    tokens = torch.randn(8, A, 16)
    state = torch.randint(0, 2, (8, 9)).float()
    valid = torch.ones(8, dtype=torch.bool)
    optimizer = torch.optim.Adam(module.parameters(), 1e-3)
    losses = []
    for _ in range(150):
        loss_state, loss_kl = module.loss(module(tokens), state, valid)
        optimizer.zero_grad()
        (loss_state + 1e-3 * loss_kl).backward()
        optimizer.step()
        losses.append(loss_state.item())
    assert losses[-1] < 0.3 * losses[0]


def test_action_guidance(core):
    module = core.HighLevelActionGuidance(32)
    ego = torch.randn(T, B, 1, 32)
    action = torch.tensor([[1, 1], [4, 2]])
    assert torch.allclose(module(ego, action), ego)
    torch.nn.init.normal_(module.attn.out_proj.weight)
    changed = module(ego, torch.tensor([[1, 1], [2, 2]])) - module(ego, action)
    assert changed[:, 0].abs().max() < 1e-6
    assert changed[:, 1].abs().max() > 1e-3


def test_encode_meta_action(core):
    assert core.encode_meta_action('Keep', 'straight') == [1, 1]
    assert core.encode_meta_action('deceleration', ' Left ') == [4, 2]
    assert core.encode_meta_action('fly', 'up') == [0, 0]
