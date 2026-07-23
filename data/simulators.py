"""
Path simulators for Sig-OT budget calibration experiments.
All functions return log-price or reserve paths as float64 numpy arrays.
"""
import numpy as np
from typing import Optional


def simulate_gbm(
    n_paths: int, n_steps: int, T: float,
    mu: float, sigma: float, S0: float = 1.0,
    seed: Optional[int] = None
) -> np.ndarray:
    """Exact log-Euler GBM simulation. Returns log-price paths (n_paths, n_steps+1)."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    increments = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    log_paths[:, 1:] = np.cumsum(increments, axis=1)
    return log_paths


def simulate_merton(
    n_paths: int, n_steps: int, T: float,
    mu: float, sigma: float, lam: float,
    m_J: float, s_J: float, S0: float = 1.0,
    seed: Optional[int] = None
) -> np.ndarray:
    """Merton jump-diffusion log-price paths (piecewise-linear interpolation on grid)."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))
    diffusion = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
    N_jumps = rng.poisson(lam * dt, size=(n_paths, n_steps))
    max_j = max(int(N_jumps.max()), 0)
    jump_contrib = np.zeros((n_paths, n_steps), dtype=np.float64)
    if max_j > 0:
        jump_sizes = rng.normal(m_J, s_J, size=(n_paths, n_steps, max_j))
        for k in range(max_j):
            mask = N_jumps > k
            jump_contrib[mask] += jump_sizes[:, :, k][mask]
    log_increments = diffusion + jump_contrib
    log_paths = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    log_paths[:, 1:] = np.cumsum(log_increments, axis=1)
    return log_paths


def simulate_crisis_mixture(
    n_paths: int, n_steps: int, T: float,
    seed: Optional[int] = None
) -> np.ndarray:
    """Crisis mixture: 0.90*GBM(0.05,0.20) + 0.10*GBM(-0.20,0.40)."""
    rng = np.random.default_rng(seed)
    is_crisis = rng.random(n_paths) < 0.10
    n_normal = int((~is_crisis).sum())
    n_crisis = int(is_crisis.sum())
    s1 = int(rng.integers(1, 2 ** 31))
    s2 = int(rng.integers(1, 2 ** 31))
    normal_paths = simulate_gbm(n_normal, n_steps, T, mu=0.05, sigma=0.20, seed=s1)
    crisis_paths = simulate_gbm(n_crisis, n_steps, T, mu=-0.20, sigma=0.40, seed=s2)
    log_paths = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    log_paths[~is_crisis] = normal_paths
    log_paths[is_crisis] = crisis_paths
    return log_paths


def simulate_heston(
    n_paths: int, n_steps: int, T: float,
    mu: float = 0.05, kappa: float = 2.0, theta: float = 0.04,
    xi: float = 0.3, rho: float = -0.7, V0: float = 0.04,
    seed: Optional[int] = None
) -> np.ndarray:
    """Heston SV model log-price paths via Euler discretization."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    log_S = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    V = np.full(n_paths, V0, dtype=np.float64)
    sqrt_1_rho2 = np.sqrt(max(1 - rho ** 2, 0.0))
    for t in range(n_steps):
        Z1 = rng.standard_normal(n_paths)
        Z2 = rng.standard_normal(n_paths)
        Wv = Z1
        Ws = rho * Z1 + sqrt_1_rho2 * Z2
        V_pos = np.maximum(V, 0.0)
        sqrt_Vdt = np.sqrt(V_pos * dt)
        log_S[:, t + 1] = log_S[:, t] + (mu - 0.5 * V_pos) * dt + sqrt_Vdt * Ws
        V = V + kappa * (theta - V_pos) * dt + xi * sqrt_Vdt * Wv
        V = np.maximum(V, 0.0)
    return log_S


def simulate_cev(
    n_paths: int, n_steps: int, T: float,
    mu: float = 0.05, sigma: float = 0.20, gamma: float = 0.5,
    S0: float = 1.0, seed: Optional[int] = None
) -> np.ndarray:
    """CEV model log-price paths via Euler on S, then take log."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    S = np.full(n_paths, S0, dtype=np.float64)
    log_S = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    for t in range(n_steps):
        Z = rng.standard_normal(n_paths)
        S_pos = np.maximum(S, 1e-10)
        S = S_pos + mu * S_pos * dt + sigma * S_pos ** gamma * np.sqrt(dt) * Z
        S = np.maximum(S, 1e-10)
        log_S[:, t + 1] = np.log(S / S0)
    return log_S


def simulate_brownian_reserve(
    n_paths: int, n_steps: int, T: float,
    eta: float = 0.1, nu: float = 1.0,
    pareto_alpha: float = 2.2, pareto_scale: float = 1.0,
    seed: Optional[int] = None
) -> np.ndarray:
    """Brownian reserve approximation R_t^B = eta*nu*m1*t - sqrt(nu*m2)*B_t.

    Pareto (Lomax) moments: m1 = scale/(alpha-1), m2 = 2*scale^2/((alpha-1)*(alpha-2)).
    """
    m1 = pareto_scale / (pareto_alpha - 1)
    m2 = 2.0 * pareto_scale ** 2 / ((pareto_alpha - 1) * (pareto_alpha - 2))
    drift = eta * nu * m1
    vol = np.sqrt(nu * m2)
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    time_grid = np.linspace(0, T, n_steps + 1)
    Z = rng.standard_normal((n_paths, n_steps))
    bm_increments = np.sqrt(dt) * Z
    bm = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    bm[:, 1:] = np.cumsum(bm_increments, axis=1)
    reserve = drift * time_grid[np.newaxis, :] - vol * bm
    return reserve.astype(np.float64)


def simulate_cramer_lundberg(
    n_paths: int, n_steps: int, T: float,
    eta: float = 0.1, nu: float = 1.0,
    pareto_alpha: float = 2.2, pareto_scale: float = 1.0,
    seed: Optional[int] = None
) -> np.ndarray:
    """Cramér-Lundberg reserve with Pareto (Lomax) claims.

    Premium rate = (1+eta)*nu*m1. Claims: Y ~ Pareto (Lomax) with
    P(Y>y) = (scale/(scale+y))^alpha, so Y = scale*(U^{-1/alpha}-1).
    """
    m1 = pareto_scale / (pareto_alpha - 1)
    premium_rate = (1 + eta) * nu * m1
    rng = np.random.default_rng(seed)
    time_grid = np.linspace(0, T, n_steps + 1)
    reserve = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    # Premium income
    reserve += premium_rate * time_grid[np.newaxis, :]
    # Vectorized: generate all claims at once
    total_expected = int(np.ceil(nu * T * n_paths * 3))  # generous upper bound
    n_claims_per_path = rng.poisson(nu * T, size=n_paths)
    for i in range(n_paths):
        nc = n_claims_per_path[i]
        if nc > 0:
            claim_times = np.sort(rng.uniform(0, T, nc))
            U = rng.uniform(0, 1, nc)
            claim_sizes = pareto_scale * (U ** (-1.0 / pareto_alpha) - 1.0)
            # Accumulate claims onto grid
            indices = np.searchsorted(time_grid, claim_times, side='right') - 1
            indices = np.clip(indices, 0, n_steps)
            cum_claims = np.zeros(n_steps + 1, dtype=np.float64)
            for idx_c, cs in zip(indices, claim_sizes):
                cum_claims[idx_c:] += cs
            reserve[i, :] -= cum_claims
    return reserve
