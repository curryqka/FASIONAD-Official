"""Choose the switch thresholds for a target share of slow-system calls."""
import argparse
import pickle

import numpy as np


def calibrate(reward, uncertainty, slow_rate, iterations=50):
    """Tighten both thresholds together until the target share is reached.

    A sample needs the slow system if ``reward <= reward_thr`` or
    ``uncertainty >= uncertainty_thr``.
    """
    def switch(q):
        reward_thr = np.quantile(reward, q)
        uncertainty_thr = np.quantile(uncertainty, 1 - q)
        slow = (reward <= reward_thr) | (uncertainty >= uncertainty_thr)
        return float(reward_thr), float(uncertainty_thr), float(slow.mean())

    low, high = 0.0, slow_rate
    for _ in range(iterations):
        q = (low + high) / 2
        if switch(q)[2] > slow_rate:
            high = q
        else:
            low = q
    return switch(low)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', help='file written by tools/test.py --out')
    parser.add_argument('--slow-rate', type=float, default=0.0874,
                        help='target share; the paper reports 8.74%%')
    args = parser.parse_args()
    with open(args.results, 'rb') as f:
        results = [result['pts_bbox'] for result in pickle.load(f)]
    reward = np.array([result['reward'] for result in results])
    uncertainty = np.array([result['uncertainty'] for result in results])
    reward_thr, uncertainty_thr, rate = calibrate(reward, uncertainty,
                                                  args.slow_rate)
    print(f'reward_thr={reward_thr:.6g}, '
          f'uncertainty_thr={uncertainty_thr:.6g}, slow rate {rate:.2%}')


if __name__ == '__main__':
    main()
