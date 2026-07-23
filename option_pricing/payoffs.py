"""Discounted path-dependent option payoffs for Asian and Lookback calls."""
import numpy as np


def log_to_price(log_paths: np.ndarray, S0: float = 100.0) -> np.ndarray:
    """Convert log-price paths to price paths. S_t = S0 * exp(X_t)."""
    return S0 * np.exp(log_paths)


def asian_call_payoff(
    S_paths: np.ndarray, K: float, r: float, T: float
) -> np.ndarray:
    """Discounted Asian call payoff: exp(-rT) * max(mean(S_{t_1},...,S_{t_m}) - K, 0).

    Monitoring from t_1 to t_m (excludes t=0).

    Args:
        S_paths: (n_paths, n_steps+1) price paths
        K: strike
        r: risk-free rate
        T: maturity

    Returns:
        (n_paths,) discounted payoffs
    """
    avg_price = np.mean(S_paths[:, 1:], axis=1)
    payoff = np.maximum(avg_price - K, 0.0)
    return np.exp(-r * T) * payoff


def lookback_call_payoff(
    S_paths: np.ndarray, K: float, r: float, T: float
) -> np.ndarray:
    """Discounted lookback call payoff: exp(-rT) * max(max_{0<=i<=m} S_{t_i} - K, 0).

    Args:
        S_paths: (n_paths, n_steps+1) price paths
        K: strike
        r: risk-free rate
        T: maturity

    Returns:
        (n_paths,) discounted payoffs
    """
    max_price = np.max(S_paths, axis=1)
    payoff = np.maximum(max_price - K, 0.0)
    return np.exp(-r * T) * payoff
