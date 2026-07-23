"""Reserve-risk path functionals for exp_8 and exp_9."""
import numpy as np


def f_constant(reserve: np.ndarray) -> np.ndarray:
    """sup_t(-R_t): constant boundary crossing functional.

    Args:
        reserve: (n_paths, n_steps+1)
    Returns: (n_paths,)
    """
    return np.max(-reserve, axis=1)


def f_sinusoidal(reserve: np.ndarray, T: float, a: float = 1.0) -> np.ndarray:
    """sup_t(-R_t + a*sin^2(pi*t/T)): sinusoidal vulnerability.

    Args:
        reserve: (n_paths, n_steps+1)
        T: time horizon
        a: amplitude (documented assumption: a=1.0)
    Returns: (n_paths,)
    """
    n_steps = reserve.shape[1] - 1
    time_grid = np.linspace(0, T, n_steps + 1)
    sin2 = np.sin(np.pi * time_grid / T) ** 2
    values = -reserve + a * sin2[np.newaxis, :]
    return np.max(values, axis=1)


def f_early_shortfall(reserve: np.ndarray, T: float, rho: float = 0.5) -> np.ndarray:
    """sup_t((1+rho*(1-t/T))*(-R_t)): early shortfall.

    Args:
        reserve: (n_paths, n_steps+1)
        T: time horizon
        rho: loading parameter (documented assumption: rho=0.5)
    Returns: (n_paths,)
    """
    n_steps = reserve.shape[1] - 1
    time_grid = np.linspace(0, T, n_steps + 1)
    weight = 1.0 + rho * (1.0 - time_grid / T)
    values = weight[np.newaxis, :] * (-reserve)
    return np.max(values, axis=1)


def f_max_drawdown(reserve: np.ndarray) -> np.ndarray:
    """sup_t(max_{s<=t} R_s - R_t): maximum drawdown of reserve.

    Args:
        reserve: (n_paths, n_steps+1)
    Returns: (n_paths,)
    """
    running_max = np.maximum.accumulate(reserve, axis=1)
    drawdown = running_max - reserve
    return np.max(drawdown, axis=1)
