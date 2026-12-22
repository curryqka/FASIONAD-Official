"""Laplace-based uncertainty and the fast/slow switch."""
import math

import torch


def laplace_uncertainty(reward, b=1.0):
    """Mean Laplace negative log-likelihood of the candidate rewards.

    The location parameter of every step is the mean predicted reward of the
    candidates that share a navigation command. Candidates that disagree give
    a low likelihood and therefore a high uncertainty.

    Args:
        reward (Tensor): [B, M, K, T]
        b (float): scale of the Laplace distribution
    Returns:
        Tensor: [B, M]
    """
    if b <= 0:
        raise ValueError(f'b must be positive, got {b}')
    deviation = (reward - reward.mean(dim=2, keepdim=True)).abs()
    return (deviation / b + math.log(2 * b)).mean(dim=(2, 3))


def needs_slow_system(reward, uncertainty, reward_thr, uncertainty_thr):
    """Fast mode needs a high reward *and* a low uncertainty; otherwise the
    slow system is consulted.

    Args:
        reward (Tensor): [B, M] mean reward of the selected candidate
        uncertainty (Tensor): [B, M]
    Returns:
        BoolTensor: [B, M]
    """
    fast = (reward > reward_thr) & (uncertainty < uncertainty_thr)
    return torch.logical_not(fast)
