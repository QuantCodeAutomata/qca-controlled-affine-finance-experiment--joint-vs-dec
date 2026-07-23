"""
Signature extraction and path augmentation for Sig-OT experiments.

iisignature word ordering for 2D path (dim0=t, dim1=X):
  Depth-1: t=0, X=1
  Depth-2: tt=2, tX=3, Xt=4, XX=5
  Depth-3: ttt=6, ttX=7, tXt=8, tXX=9, Xtt=10, XtX=11, XXt=12, XXX=13
  Depth-4: tttt=14, tttX=15, ttXt=16, ttXX=17, tXtt=18, tXtX=19, tXXt=20,
           tXXX=21, Xttt=22, XttX=23, XtXt=24, XtXX=25, XXtt=26, XXtX=27,
           XXXt=28, XXXX=29
"""
import numpy as np
import iisignature
from typing import List, Dict, Optional


def _generate_words(dim_names: List[str], length: int) -> List[List[str]]:
    """Generate all words of given length over dim_names in lex order."""
    if length == 0:
        return [[]]
    result = []
    for d in dim_names:
        for rest in _generate_words(dim_names, length - 1):
            result.append([d] + rest)
    return result


def build_word_index_map(depth: int, n_dim: int = 2) -> Dict[str, int]:
    """Build mapping from word string to iisignature flat index.

    For n_dim=2 path (t, X), at depth d the words are all length-d
    strings over {'t','X'} in lex order, appended after all shallower words.
    """
    if n_dim == 2:
        dim_names = ['t', 'X']
    elif n_dim == 3:
        dim_names = ['t', 'X', 'RV']
    elif n_dim == 4:
        dim_names = ['t', 'R', 'Rmin', 'Rmax']
    else:
        dim_names = [f'd{i}' for i in range(n_dim)]

    word_to_idx: Dict[str, int] = {}
    idx = 0
    for d in range(1, depth + 1):
        words_at_depth = _generate_words(dim_names, d)
        for word in words_at_depth:
            word_to_idx[''.join(word)] = idx
            idx += 1
    return word_to_idx


def get_word_indices(words: List[str], depth: int, n_dim: int = 2) -> List[int]:
    """Get iisignature flat indices for a list of words."""
    word_map = build_word_index_map(depth, n_dim)
    return [word_map[w] for w in words]


def get_all_words(depth: int, n_dim: int = 2) -> List[str]:
    """Get all word strings up to given depth for an n_dim-dimensional path."""
    if n_dim == 2:
        dim_names = ['t', 'X']
    elif n_dim == 3:
        dim_names = ['t', 'X', 'RV']
    elif n_dim == 4:
        dim_names = ['t', 'R', 'Rmin', 'Rmax']
    else:
        dim_names = [f'd{i}' for i in range(n_dim)]

    words = []
    for d in range(1, depth + 1):
        for w in _generate_words(dim_names, d):
            words.append(''.join(w))
    return words


def augment_path(log_prices: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Convert log-price paths to time-augmented representation (t/T, X_t).

    Args:
        log_prices: shape (n_paths, n_steps+1)
        T: time horizon (for normalization)

    Returns:
        shape (n_paths, n_steps+1, 2), channel 0 = t/T, channel 1 = X_t
    """
    n_paths, n_steps_plus1 = log_prices.shape
    time_grid = np.linspace(0.0, 1.0, n_steps_plus1)
    augmented = np.empty((n_paths, n_steps_plus1, 2), dtype=np.float64)
    augmented[:, :, 0] = time_grid[np.newaxis, :]
    augmented[:, :, 1] = log_prices
    return augmented


def augment_reserve_path(
    reserve: np.ndarray, T: float = 1.0, include_extrema: bool = True
) -> np.ndarray:
    """Augment reserve paths with normalized time and optional running min/max.

    Args:
        reserve: shape (n_paths, n_steps+1)
        T: time horizon
        include_extrema: if True, return 4-channel (t/T, R, Rmin, Rmax);
                         if False, return 2-channel (t/T, R)

    Returns:
        shape (n_paths, n_steps+1, 2 or 4)
    """
    n_paths, n_steps_plus1 = reserve.shape
    time_grid = np.linspace(0.0, 1.0, n_steps_plus1)
    t_channel = np.broadcast_to(time_grid, (n_paths, n_steps_plus1)).copy()
    if include_extrema:
        running_min = np.minimum.accumulate(reserve, axis=1)
        running_max = np.maximum.accumulate(reserve, axis=1)
        return np.stack([t_channel, reserve, running_min, running_max], axis=2).astype(np.float64)
    else:
        return np.stack([t_channel, reserve], axis=2).astype(np.float64)


def compute_signatures_batch(
    paths: np.ndarray, depth: int, batch_size: int = 500
) -> np.ndarray:
    """Compute iisignature geometric signatures for a batch of paths.

    Args:
        paths: shape (n_paths, n_steps+1, dim)
        depth: truncation depth
        batch_size: internal batch size (paths processed together)

    Returns:
        shape (n_paths, sig_len)
    """
    n_paths, n_steps_plus1, dim = paths.shape
    sig_len = iisignature.siglength(dim, depth)
    signatures = np.zeros((n_paths, sig_len), dtype=np.float64)

    for i in range(n_paths):
        path_i = np.ascontiguousarray(paths[i], dtype=np.float64)
        signatures[i] = iisignature.sig(path_i, depth)

    return signatures
