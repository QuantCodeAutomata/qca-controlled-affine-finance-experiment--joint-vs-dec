"""
Shared pipeline for reserve-risk experiments (exp_8, exp_9).

DOCUMENTED ASSUMPTIONS for missing paper parameters:
  - Pareto scale: 1.0  (tail index 2.2 → m1≈0.833, m2≈8.333)
  - Sinusoidal amplitude a: 1.0
  - Early-shortfall loading rho: 0.5
  - Preliminary lasso tuning: 3-fold CV
  - Postlink: monotone 1-Lipschitz isotonic regression
"""
import numpy as np
import pandas as pd
from typing import List, Optional, Tuple, Dict

from data.simulators import simulate_brownian_reserve, simulate_cramer_lundberg
from features.signatures import augment_reserve_path, compute_signatures_batch, get_all_words, get_word_indices
from features.scaling import fit_mad_scales, normalize_signatures
from ot_calibration.joint_decoupled import compute_joint_budgets_minibatch
from models.weighted_lasso import fit_weighted_lasso, fit_preliminary_lasso
from models.monotone_lipschitz import MonotoneLipschitzPostlink
from reserve.functionals import f_constant, f_sinusoidal, f_early_shortfall, f_max_drawdown
from src.robust_probability import compute_robust_probability
from sklearn.metrics import r2_score

# ── Documented assumption parameters ──
PARETO_ALPHA = 2.2
PARETO_SCALE = 1.0   # documented assumption: not stated in paper
A_SIN = 1.0          # documented assumption
RHO_EARLY = 0.5      # documented assumption

FUNCTIONALS = {
    'constant':    lambda R, T: f_constant(R),
    'sinusoidal':  lambda R, T: f_sinusoidal(R, T, a=A_SIN),
    'early':       lambda R, T: f_early_shortfall(R, T, rho=RHO_EARLY),
    'drawdown':    lambda R, T: f_max_drawdown(R),
}


def run_reserve_scenario(
    rep: int,
    functional_name: str,
    thresholds: List[float],
    T: float,
    n_steps: int,
    n_fit: int,
    n_train: int,
    n_calib: int,
    n_eval: int,
    depth: int,
    alpha_lasso: float,
    n_batches: int,
    batch_size: int,
    reg: float,
    include_extrema: bool = True,
    n_dim_override: Optional[int] = None,
    base_seed_offset: int = 0,
) -> Dict:
    """Run one complete reserve-risk surrogate pipeline.

    Args:
        rep: replicate index (for seeding)
        functional_name: one of 'constant','sinusoidal','early','drawdown'
        thresholds: list of capital thresholds u for probability estimation
        T: horizon
        n_steps: number of time steps on the grid
        n_fit: total fitting sample size
        n_train: training split of fitting sample
        n_calib: calibration sample size per law
        n_eval: evaluation sample size per law
        depth: signature truncation depth
        alpha_lasso: weighted-lasso penalty
        n_batches, batch_size, reg: OT mini-batch settings
        include_extrema: if True use (t/T,R,Rmin,Rmax); else (t/T,R)
        n_dim_override: override n_dim for word indexing (if None inferred)
        base_seed_offset: additional seed shift for rep isolation

    Returns:
        dict with all output metrics
    """
    base_seed = rep * 2_000_000 + base_seed_offset + hash(functional_name) % 100_000
    n_dim = 4 if include_extrema else 2
    if n_dim_override is not None:
        n_dim = n_dim_override

    # ── Simulate ──────────────────────────────────────────────────
    R_fit = simulate_brownian_reserve(
        n_fit, n_steps, T, pareto_alpha=PARETO_ALPHA, pareto_scale=PARETO_SCALE,
        seed=base_seed
    )
    R_b_cal = simulate_brownian_reserve(
        n_calib, n_steps, T, pareto_alpha=PARETO_ALPHA, pareto_scale=PARETO_SCALE,
        seed=base_seed + 1
    )
    R_s_cal = simulate_cramer_lundberg(
        n_calib, n_steps, T, pareto_alpha=PARETO_ALPHA, pareto_scale=PARETO_SCALE,
        seed=base_seed + 2
    )
    R_b_ev = simulate_brownian_reserve(
        n_eval, n_steps, T, pareto_alpha=PARETO_ALPHA, pareto_scale=PARETO_SCALE,
        seed=base_seed + 3
    )
    R_s_ev = simulate_cramer_lundberg(
        n_eval, n_steps, T, pareto_alpha=PARETO_ALPHA, pareto_scale=PARETO_SCALE,
        seed=base_seed + 4
    )

    # ── Lifted representation ────────────────────────────────────
    paths_fit_aug = augment_reserve_path(R_fit, T, include_extrema=include_extrema)
    paths_bc_aug  = augment_reserve_path(R_b_cal, T, include_extrema=include_extrema)
    paths_sc_aug  = augment_reserve_path(R_s_cal, T, include_extrema=include_extrema)
    paths_be_aug  = augment_reserve_path(R_b_ev, T, include_extrema=include_extrema)
    paths_se_aug  = augment_reserve_path(R_s_ev, T, include_extrema=include_extrema)

    # ── Signatures ───────────────────────────────────────────────
    all_words = get_all_words(depth, n_dim)
    word_idx = get_word_indices(all_words, depth, n_dim)

    sig_fit = compute_signatures_batch(paths_fit_aug, depth, batch_size=200)
    sig_bc  = compute_signatures_batch(paths_bc_aug,  depth, batch_size=200)
    sig_sc  = compute_signatures_batch(paths_sc_aug,  depth, batch_size=200)
    sig_be  = compute_signatures_batch(paths_be_aug,  depth, batch_size=200)
    sig_se  = compute_signatures_batch(paths_se_aug,  depth, batch_size=200)

    # ── MAD scaling (on baseline fitting sample) ────────────────
    scales = fit_mad_scales(sig_fit, word_idx)
    phi_fit = normalize_signatures(sig_fit, word_idx, scales)
    phi_bc  = normalize_signatures(sig_bc,  word_idx, scales)
    phi_sc  = normalize_signatures(sig_sc,  word_idx, scales)
    phi_be  = normalize_signatures(sig_be,  word_idx, scales)
    phi_se  = normalize_signatures(sig_se,  word_idx, scales)

    phi_train = phi_fit[:n_train]
    phi_hold  = phi_fit[n_train:]

    # ── Target functional ────────────────────────────────────────
    fn = FUNCTIONALS[functional_name]
    y_all   = fn(R_fit, T)
    y_train = y_all[:n_train]
    y_hold  = y_all[n_train:]
    y_be    = fn(R_b_ev, T)
    y_se    = fn(R_s_ev, T)

    # ── Preliminary lasso ────────────────────────────────────────
    ell_pre, beta_pre = fit_preliminary_lasso(phi_train, y_train, cv=3)
    abs_ell_pre = np.abs(ell_pre)

    # ── Joint OT budget ──────────────────────────────────────────
    delta_joint = compute_joint_budgets_minibatch(
        phi_bc, phi_sc, abs_ell_pre,
        n_batches=n_batches, batch_size=batch_size, reg=reg, seed=base_seed + 5
    )

    # ── Weighted lasso ───────────────────────────────────────────
    ell_hat, beta_hat = fit_weighted_lasso(
        phi_train, y_train, delta_joint, alpha=float(alpha_lasso)
    )
    kappa = float(np.abs(ell_hat) @ delta_joint)

    # ── Postlink ─────────────────────────────────────────────────
    s_train = phi_train @ ell_hat + beta_hat
    s_hold  = phi_hold  @ ell_hat + beta_hat
    postlink = MonotoneLipschitzPostlink().fit(s_train, y_train)
    g_hold  = postlink.predict(s_hold)
    r2 = float(r2_score(y_hold, g_hold))

    # ── Evaluation scores ────────────────────────────────────────
    s_be = phi_be @ ell_hat + beta_hat

    # ── Adaptive thresholds from baseline evaluation quantiles ───
    # When explicit thresholds are out of the postlink range, fall back to
    # quantile-based thresholds that are always within the training distribution.
    q_levels = [0.90, 0.95, 0.99, 0.995, 0.999]
    adaptive_thresholds = [float(np.quantile(y_be, q)) for q in q_levels]
    postlink_max = float(postlink.y_lip[-1])
    if thresholds is None or all(u > postlink_max for u in thresholds):
        effective_thresholds = adaptive_thresholds
        used_adaptive = True
    else:
        # Filter to thresholds within postlink range; supplement with adaptive ones
        in_range = [u for u in thresholds if u <= postlink_max]
        effective_thresholds = in_range if in_range else adaptive_thresholds
        used_adaptive = (effective_thresholds != list(thresholds))

    # ── Per-threshold metrics ────────────────────────────────────
    threshold_rows = []
    for u in effective_thresholds:
        tau_u = postlink.find_threshold(u)
        if np.isinf(tau_u):
            robust_prob = 0.0
            u_star = float('nan')
        else:
            robust_prob, u_star = compute_robust_probability(s_be, tau_u, kappa)

        p_base   = float(np.mean(y_be >= u))
        p_stress = float(np.mean(y_se >= u))

        base_over_stress = p_base / p_stress if p_stress > 0 else float('nan')
        sigot_over_stress = robust_prob / p_stress if p_stress > 0 else float('nan')

        threshold_rows.append({
            'u': u, 'p_base': p_base, 'p_stress': p_stress,
            'p_robust': robust_prob, 'u_star': u_star,
            'base_over_stress': base_over_stress,
            'sigot_over_stress': sigot_over_stress,
            'kappa': kappa, 'r2': r2,
        })

    return {
        'rep': rep,
        'functional': functional_name,
        'include_extrema': include_extrema,
        'kappa': kappa,
        'r2': r2,
        'E_P0_y': float(y_be.mean()),
        'E_P1_y': float(y_se.mean()),
        'shift': float(y_se.mean()) - float(y_be.mean()),
        'used_adaptive_thresholds': used_adaptive,
        'effective_thresholds': effective_thresholds,
        'threshold_results': threshold_rows,
    }
