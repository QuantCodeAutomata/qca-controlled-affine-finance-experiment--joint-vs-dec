"""
Monotone 1-Lipschitz postlink for Sig-OT surrogate refinement.

Fits a nondecreasing function g with slope in [0,1] mapping affine surrogate
scores to payoff/functional values. Because g is 1-Lipschitz and monotone, the
effective OT budget kappa = sum_I |ell_I| delta_I^joint is preserved for the
composed surrogate G_hat(x) = g(s_hat(x)).
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression


class MonotoneLipschitzPostlink:
    """Isotonic regression with slope clipped to [0, 1] to enforce 1-Lipschitz."""

    def __init__(self) -> None:
        self.x_sorted: np.ndarray | None = None
        self.y_lip: np.ndarray | None = None

    def fit(self, scores: np.ndarray, targets: np.ndarray) -> 'MonotoneLipschitzPostlink':
        """Fit postlink on (score, target) pairs from training data.

        Steps:
        1. Sort by score.
        2. Fit isotonic regression (nondecreasing).
        3. Project pairwise slopes onto [0, 1] to enforce 1-Lipschitz.

        Args:
            scores: (n,) affine surrogate scores
            targets: (n,) target functional/payoff values
        """
        sort_idx = np.argsort(scores)
        x = scores[sort_idx].astype(np.float64)
        y = targets[sort_idx].astype(np.float64)

        iso = IsotonicRegression(increasing=True, out_of_bounds='clip')
        y_iso = iso.fit_transform(x, y)

        # Enforce 1-Lipschitz by clipping slopes to [0, 1]
        y_lip = y_iso.copy()
        for i in range(1, len(x)):
            dx = x[i] - x[i - 1]
            if dx > 1e-15:
                dy = y_lip[i] - y_lip[i - 1]
                slope = dy / dx
                if slope > 1.0:
                    y_lip[i] = y_lip[i - 1] + dx
                elif slope < 0.0:
                    y_lip[i] = y_lip[i - 1]

        self.x_sorted = x
        self.y_lip = y_lip
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        """Apply postlink via linear interpolation on fitted grid.

        Args:
            scores: (n,) new score values

        Returns:
            (n,) postlinked values
        """
        assert self.x_sorted is not None, "Call fit() first."
        return np.interp(scores, self.x_sorted, self.y_lip)

    def find_threshold(self, u: float) -> float:
        """Find tau_u = inf{t : g(t) >= u}.

        Args:
            u: threshold value in target space

        Returns:
            tau_u: corresponding score threshold (or +inf if unreachable)
        """
        assert self.y_lip is not None, "Call fit() first."
        if u <= self.y_lip[0]:
            return float(self.x_sorted[0])
        if u > self.y_lip[-1]:
            return float(np.inf)
        idx = np.searchsorted(self.y_lip, u, side='left')
        idx = min(idx, len(self.x_sorted) - 1)
        return float(self.x_sorted[idx])
