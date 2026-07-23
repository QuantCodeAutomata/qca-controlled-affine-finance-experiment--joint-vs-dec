"""
Threshold-shift robust probability computation.

For a fixed baseline law P0 and effective budget kappa, the robust probability
of the event {s >= b} is:
  - If kappa >= mean(D_i) where D_i = max(b - s_i, 0): robust_prob = 1
  - Else: find u* s.t. mean(D_i * 1{D_i <= u*}) = kappa, then
          robust_prob = P0hat(s_i >= b - u*)
"""
import numpy as np
from typing import Tuple


def compute_robust_probability(
    scores: np.ndarray,
    threshold_b: float,
    kappa: float,
) -> Tuple[float, float]:
    """Compute robust tail probability via threshold-shift formula.

    Args:
        scores: (n,) baseline score values s_risk(x_i)
        threshold_b: scalar threshold b
        kappa: effective budget sum_I |ell_I| delta_I

    Returns:
        (robust_prob, u_star): robust probability and u* (0.0 if kappa covers all)
    """
    D = np.maximum(threshold_b - scores, 0.0)
    mean_D = float(np.mean(D))

    if kappa >= mean_D:
        return 1.0, 0.0

    # h_n(u) = mean(D_i * 1{D_i <= u}), nondecreasing in u
    # Solve h_n(u*) = kappa by binary search on the empirical support
    D_sorted = np.sort(D)
    D_cumsum = np.cumsum(D_sorted)
    n = len(D_sorted)

    def h_n(u: float) -> float:
        # mean(D * 1{D <= u})
        idx = np.searchsorted(D_sorted, u, side='right')
        if idx == 0:
            return 0.0
        return float(D_cumsum[idx - 1]) / n

    # Binary search for u*
    lo, hi = 0.0, float(D_sorted[-1])

    # Edge case: h_n at max should equal mean_D (already checked kappa < mean_D)
    if h_n(hi) < kappa:
        # Numerical issue: kappa slightly above h_n(max); clamp robust_prob to 1
        return 1.0, float(hi)

    for _ in range(64):
        mid = (lo + hi) / 2.0
        if h_n(mid) < kappa:
            lo = mid
        else:
            hi = mid

    u_star = hi
    # Robust probability: P0hat(s_i >= b - u*)
    adjusted_threshold = threshold_b - u_star
    robust_prob = float(np.mean(scores >= adjusted_threshold))

    return robust_prob, float(u_star)
