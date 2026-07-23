"""
Budget-aware weighted lasso implementation.

Minimizes: mean((F - beta - sum_I ell_I phi_I)^2) + alpha * sum_I w_I |ell_I|

Solved via re-scaling: z_I = phi_I / max(w_I, floor), then standard lasso on z,
then ell_I = theta_I / max(w_I, floor).
"""
import numpy as np
from sklearn.linear_model import Lasso, LassoCV
from typing import Tuple


def fit_weighted_lasso(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    alpha: float = 1.0,
    floor_weight: float = 1e-12,
    fit_intercept: bool = True,
) -> Tuple[np.ndarray, float]:
    """Fit budget-aware weighted lasso via feature rescaling.

    Args:
        X: (n, p) normalized feature matrix
        y: (n,) target values
        weights: (p,) coordinate weights delta_I (e.g., from OT budget)
        alpha: lasso penalty strength
        floor_weight: minimum weight to avoid division by zero
        fit_intercept: whether to fit intercept

    Returns:
        (ell, intercept): (p,) coefficient vector and scalar intercept
    """
    w = np.maximum(weights, floor_weight).astype(np.float64)
    Z = X / w[np.newaxis, :]  # rescaled features

    if alpha <= 1e-10:
        # Nearly unpenalized: use ridge-like ordinary least squares
        from sklearn.linear_model import Ridge
        model = Ridge(alpha=1e-8, fit_intercept=fit_intercept)
    else:
        model = Lasso(alpha=alpha, fit_intercept=fit_intercept, max_iter=20000,
                      tol=1e-6)
    model.fit(Z, y)
    theta = model.coef_
    ell = theta / w
    intercept = float(model.intercept_) if fit_intercept else 0.0
    return ell.astype(np.float64), intercept


def fit_preliminary_lasso(
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    fit_intercept: bool = True,
    n_alphas: int = 50,
) -> Tuple[np.ndarray, float]:
    """Fit preliminary lasso with cross-validation to select penalty.

    Args:
        X: (n, p) normalized feature matrix
        y: (n,) target values
        cv: number of CV folds
        fit_intercept: whether to fit intercept
        n_alphas: number of alpha candidates in grid

    Returns:
        (ell, intercept): fitted coefficient vector and intercept
    """
    model = LassoCV(cv=cv, fit_intercept=fit_intercept, max_iter=20000,
                    n_alphas=n_alphas, tol=1e-6, n_jobs=1)
    model.fit(X, y)
    ell = model.coef_.astype(np.float64)
    intercept = float(model.intercept_) if fit_intercept else 0.0
    return ell, intercept
