"""MAD-based robust scaling for signature coordinates."""
import numpy as np
from typing import List


def fit_mad_scales(
    signatures: np.ndarray,
    word_indices: List[int],
    floor: float = 1e-8
) -> np.ndarray:
    """Fit MAD scales from baseline signatures for selected word indices.

    a_I = max(1.4826 * median_j |S^I(x_j) - median_r S^I(x_r)|, floor)

    Args:
        signatures: (n, total_sig_dim) signature array for baseline paths
        word_indices: list of coordinate indices to scale
        floor: minimum scale to avoid division by zero

    Returns:
        scales: (len(word_indices),) array of MAD scales
    """
    selected = signatures[:, word_indices]
    medians = np.median(selected, axis=0)
    mad = np.median(np.abs(selected - medians[np.newaxis, :]), axis=0)
    scales = np.maximum(1.4826 * mad, floor)
    return scales.astype(np.float64)


def normalize_signatures(
    signatures: np.ndarray,
    word_indices: List[int],
    scales: np.ndarray
) -> np.ndarray:
    """Extract and normalize selected signature coordinates.

    Args:
        signatures: (n, total_sig_dim) array
        word_indices: list of coordinate indices to extract and normalize
        scales: (len(word_indices),) MAD scales from fit_mad_scales

    Returns:
        phi: (n, len(word_indices)) normalized features
    """
    selected = signatures[:, word_indices].copy().astype(np.float64)
    return selected / scales[np.newaxis, :]
