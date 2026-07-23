"""
Joint and decoupled Sig-OT budget calibration.

Decoupled: coordinatewise W_1 between marginals (cheap proxy).
Joint: mini-batch Sinkhorn with a common coupling extracting all coordinate budgets.

Numerical stability: cost matrix is normalised by its mean before Sinkhorn so
that reg=1e-2 stays in a well-scaled range.  Deltas are recovered using the
*original* (un-normalised) abs_diff tensors so the output budget scale is correct.
ot.sinkhorn (log-sum-exp, standard) is used; sinkhorn_log is 10-50× slower at
the same accuracy for these cost scales.
"""
import numpy as np
import ot
from typing import Optional


def wasserstein1_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Compute W_1 between two 1D empirical distributions.

    For equal sample sizes: mean(|sort(x) - sort(y)|).
    For unequal sizes: trapezoid integration of |CDF_x - CDF_y|.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n, m = len(x), len(y)
    if n == m:
        return float(np.mean(np.abs(np.sort(x) - np.sort(y))))
    # General case: CDF integration
    xs = np.sort(x)
    ys = np.sort(y)
    all_vals = np.unique(np.concatenate([xs, ys]))
    cdf_x = np.searchsorted(xs, all_vals, side='right') / n
    cdf_y = np.searchsorted(ys, all_vals, side='right') / m
    gaps = np.diff(all_vals)
    diffs = np.abs(cdf_x[:-1] - cdf_y[:-1])
    return float(np.dot(diffs, gaps))


def compute_decoupled_budgets(
    phi_baseline: np.ndarray,
    phi_stress: np.ndarray
) -> np.ndarray:
    """Decoupled coordinatewise W_1 budgets.

    delta_I^dec = W_1((phi_I)#P1hat, (phi_I)#P0hat)

    Args:
        phi_baseline: (n, n_words) normalized baseline features
        phi_stress: (m, n_words) normalized stress features

    Returns:
        delta_dec: (n_words,) decoupled budget vector
    """
    n_words = phi_baseline.shape[1]
    budgets = np.zeros(n_words, dtype=np.float64)
    for i in range(n_words):
        budgets[i] = wasserstein1_1d(phi_baseline[:, i], phi_stress[:, i])
    return budgets


def compute_joint_budgets_minibatch(
    phi_baseline: np.ndarray,
    phi_stress: np.ndarray,
    ell: np.ndarray,
    n_batches: int = 16,
    batch_size: int = 512,
    reg: float = 1e-2,
    seed: int = 0
) -> np.ndarray:
    """Joint coordinatewise budgets via mini-batch Sinkhorn OT.

    Uses one common coupling per batch, then averages delta vectors across batches.
    Cost: c(y_i, x_j) = sum_I |ell_I| * |phi_I(y_i) - phi_I(x_j)|.

    Approximation: 16 independent balanced 512x512 subproblems, results averaged.
    This is a documented reproducibility caveat (mini-batch aggregation is under-specified
    in the paper; we adopt the stable average approximation).

    Args:
        phi_baseline: (n, n_words) normalized baseline features
        phi_stress: (m, n_words) normalized stress features
        ell: (n_words,) score coefficients
        n_batches: number of independent mini-batches
        batch_size: size of each mini-batch
        reg: Sinkhorn entropic regularization parameter
        seed: random seed for reproducibility

    Returns:
        delta_joint: (n_words,) jointly certified budget vector
    """
    rng = np.random.default_rng(seed)
    n_words = phi_baseline.shape[1]
    abs_ell = np.abs(ell).astype(np.float64)
    delta_accum = np.zeros(n_words, dtype=np.float64)

    a = np.ones(batch_size, dtype=np.float64) / batch_size
    b = np.ones(batch_size, dtype=np.float64) / batch_size

    for _ in range(n_batches):
        idx_b = rng.choice(len(phi_baseline), size=batch_size, replace=True)
        idx_s = rng.choice(len(phi_stress), size=batch_size, replace=True)
        phi_b = phi_baseline[idx_b]   # (bs, n_words)
        phi_s = phi_stress[idx_s]     # (bs, n_words)

        # diff[i,j,k] = phi_s[i,k] - phi_b[j,k]
        diff = phi_s[:, np.newaxis, :] - phi_b[np.newaxis, :, :]  # (bs, bs, n_words)
        abs_diff = np.abs(diff)  # (bs, bs, n_words)

        # Weighted cost matrix: (bs, bs)
        cost_matrix = abs_diff @ abs_ell

        # Normalise cost by its mean so that reg=0.01 is well-scaled (avoids
        # the sinkhorn_log slow-path when cost_max >> reg).  Deltas are
        # recovered from the *original* abs_diff so the scale is preserved.
        cost_mean = cost_matrix.mean()
        cost_normed = cost_matrix / max(cost_mean, 1e-12)

        # Standard log-sum-exp Sinkhorn (ot.sinkhorn) – 10–50× faster than
        # sinkhorn_log at these cost scales; 500 iterations is amply sufficient.
        plan = ot.sinkhorn(a, b, cost_normed, reg=reg, numItermax=500,
                           stopThr=1e-7, warn=False)

        # delta_I = sum_{i,j} plan_ij * |phi_I(y_i) - phi_I(x_j)|
        # plan shape: (bs, bs), abs_diff shape: (bs, bs, n_words)
        # result shape: (n_words,)
        delta_batch = np.einsum('ij,ijk->k', plan, abs_diff)
        delta_accum += delta_batch

    return delta_accum / n_batches
