"""
Exp 4: Option Pricing – Budget-Aware Affine Signature Surrogates.

Fits sparse affine signature surrogates for Asian-call and Lookback-call payoffs
under baseline risk-neutral GBM, then evaluates robust corrections under
volatility stress.

REDUCED SETTINGS (documented):
  Paper: 20,000 fitting + 500,000 evaluation; N_STEPS=2,000; N_REPLICATES=5
  Here:  2,000 fitting + 5,000 evaluation; N_STEPS=100; N_REPLICATES=3
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data.simulators import simulate_gbm
from features.signatures import augment_path, compute_signatures_batch, get_all_words
from features.scaling import fit_mad_scales, normalize_signatures
from ot_calibration.joint_decoupled import compute_joint_budgets_minibatch
from models.weighted_lasso import fit_weighted_lasso, fit_preliminary_lasso
from models.monotone_lipschitz import MonotoneLipschitzPostlink
from option_pricing.payoffs import log_to_price, asian_call_payoff, lookback_call_payoff
from sklearn.metrics import r2_score

# ─── Parameters ────────────────────────────────────────────────
S0, T, R_F, Q = 100.0, 1.0, 0.02, 0.0
SIGMA0 = 0.20
STRESS_SIGMAS = [0.10, 0.15, 0.25, 0.30]
STRIKES = [95, 100, 105]
N_STEPS = 100           # paper: 2,000
N_FIT = 2_000           # paper: 20,000; split 80/20
N_TRAIN = 1_600
N_HOLD = 400
N_CALIB = 2_000         # paper: 20,000
N_EVAL = 5_000          # paper: 500,000
N_REPLICATES = 3        # paper: 5
DEPTH = 4
N_DIM = 2
ALPHA_FINAL = 1.0
N_BATCHES = 8           # paper: 8
BATCH_SIZE = 256        # paper: 512
REG = 1e-2

PAYOFFS = {
    'asian':    asian_call_payoff,
    'lookback': lookback_call_payoff,
}


def simulate_rn_gbm(n, n_steps, T, sigma, seed):
    """Risk-neutral GBM: mu = r - q - sigma^2/2 in log-price SDE."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    # X_t = (r-q-sigma^2/2)*t + sigma*W_t
    drift = (R_F - Q - 0.5 * sigma ** 2) * dt
    vol = sigma * np.sqrt(dt)
    increments = rng.normal(drift, vol, (n, n_steps))
    log_paths = np.zeros((n, n_steps + 1))
    log_paths[:, 1:] = np.cumsum(increments, axis=1)
    return log_paths


def _compute_features(log_paths, depth, word_list, scales=None):
    aug = augment_path(log_paths, T)
    sig = compute_signatures_batch(aug, depth)
    if word_list is None:
        return sig, None, None
    # Get indices for all words up to this depth
    from features.signatures import get_word_indices
    word_idx = get_word_indices(word_list, depth, N_DIM)
    if scales is None:
        scales = fit_mad_scales(sig, word_idx)
    phi = normalize_signatures(sig, word_idx, scales)
    return phi, word_idx, scales


def run_scenario(rep, payoff_name, K, sigma_stress):
    base_seed = rep * 500_000 + int(K) * 10_000 + int(sigma_stress * 100)

    # ── All words up to depth 4 for the augmented 2D path ──
    all_words = get_all_words(DEPTH, N_DIM)

    # ── Fitting sample (baseline sigma0) ──
    log_fit = simulate_rn_gbm(N_FIT, N_STEPS, T, SIGMA0, seed=base_seed)
    S_fit = log_to_price(log_fit, S0)
    targets_fit = PAYOFFS[payoff_name](S_fit, K, R_F, T)

    phi_fit, word_idx, scales = _compute_features(log_fit, DEPTH, all_words)
    phi_train, phi_hold = phi_fit[:N_TRAIN], phi_fit[N_TRAIN:]
    y_train, y_hold = targets_fit[:N_TRAIN], targets_fit[N_TRAIN:]

    # ── Calibration sample ──
    log_bc = simulate_rn_gbm(N_CALIB, N_STEPS, T, SIGMA0, seed=base_seed + 1)
    log_sc = simulate_rn_gbm(N_CALIB, N_STEPS, T, sigma_stress, seed=base_seed + 2)
    from features.signatures import get_word_indices
    phi_bc = normalize_signatures(compute_signatures_batch(augment_path(log_bc, T), DEPTH),
                                  word_idx, scales)
    phi_sc = normalize_signatures(compute_signatures_batch(augment_path(log_sc, T), DEPTH),
                                  word_idx, scales)

    # ── Step 1: Preliminary lasso ──
    ell_pre, beta_pre = fit_preliminary_lasso(phi_train, y_train, cv=3)

    # ── Step 2: Score-weighted joint OT budget ──
    abs_ell_pre = np.abs(ell_pre)
    delta_joint = compute_joint_budgets_minibatch(
        phi_bc, phi_sc, abs_ell_pre,
        n_batches=N_BATCHES, batch_size=BATCH_SIZE, reg=REG, seed=base_seed + 3
    )

    # ── Step 3: Budget-aware weighted lasso ──
    ell_hat, beta_hat = fit_weighted_lasso(phi_train, y_train, delta_joint,
                                           alpha=ALPHA_FINAL)
    kappa = float(np.abs(ell_hat) @ delta_joint)

    # ── Step 4: Monotone 1-Lipschitz postlink ──
    s_train = phi_train @ ell_hat + beta_hat
    s_hold = phi_hold @ ell_hat + beta_hat
    postlink = MonotoneLipschitzPostlink()
    postlink.fit(s_train, y_train)
    g_hold = postlink.predict(s_hold)
    r2 = float(r2_score(y_hold, g_hold))

    # ── Step 5: Evaluation ──
    log_be = simulate_rn_gbm(N_EVAL, N_STEPS, T, SIGMA0, seed=base_seed + 4)
    log_se = simulate_rn_gbm(N_EVAL, N_STEPS, T, sigma_stress, seed=base_seed + 5)
    S_be = log_to_price(log_be, S0)
    S_se = log_to_price(log_se, S0)
    F_base = PAYOFFS[payoff_name](S_be, K, R_F, T)
    F_stress = PAYOFFS[payoff_name](S_se, K, R_F, T)

    phi_be = normalize_signatures(compute_signatures_batch(augment_path(log_be, T), DEPTH),
                                  word_idx, scales)
    phi_se = normalize_signatures(compute_signatures_batch(augment_path(log_se, T), DEPTH),
                                  word_idx, scales)
    G_base = postlink.predict(phi_be @ ell_hat + beta_hat)
    E_P0_F = float(F_base.mean())
    E_P1_F = float(F_stress.mean())
    E_P0_G = float(G_base.mean())
    shift = E_P1_F - E_P0_F
    robust = E_P0_G + kappa

    return {
        'replicate': rep, 'payoff': payoff_name, 'K': K,
        'sigma_stress': sigma_stress, 'r2': r2,
        'E_P0_F': E_P0_F, 'E_P1_F': E_P1_F, 'E_P0_G': E_P0_G,
        'shift': shift, 'abs_shift': abs(shift),
        'kappa': kappa, 'robust': robust,
        'tightness': abs(shift) / kappa if kappa > 0 else float('nan'),
    }


def main():
    os.makedirs('results', exist_ok=True)
    rows = []
    total = N_REPLICATES * len(PAYOFFS) * len(STRIKES) * len(STRESS_SIGMAS)
    done = 0
    for rep in range(N_REPLICATES):
        for pname in PAYOFFS:
            for K in STRIKES:
                for sig in STRESS_SIGMAS:
                    print(f'  [{done+1}/{total}] rep={rep} payoff={pname} K={K} sigma={sig}',
                          flush=True)
                    try:
                        rows.append(run_scenario(rep, pname, K, sig))
                    except Exception as e:
                        print(f'    ERROR: {e}')
                    done += 1

    df = pd.DataFrame(rows)
    df.to_csv('results/exp4_raw.csv', index=False)

    summary = (df.groupby(['payoff', 'K', 'sigma_stress'])
               .agg(r2_mean=('r2', 'mean'), r2_std=('r2', 'std'),
                    kappa_mean=('kappa', 'mean'),
                    tightness_mean=('tightness', 'mean'),
                    tightness_std=('tightness', 'std'))
               .reset_index())
    summary.to_csv('results/exp4_summary.csv', index=False)

    # Plot tightness vs stress sigma for both payoffs (K=100)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, pname in zip(axes, ['asian', 'lookback']):
        sub = summary[(summary['payoff'] == pname) & (summary['K'] == 100)]
        ax.errorbar(sub['sigma_stress'], sub['tightness_mean'],
                    yerr=sub['tightness_std'], marker='o', capsize=4)
        ax.axhline(1.0, ls='--', color='red', label='|Shift|/kappa=1')
        ax.set_xlabel('Stress sigma')
        ax.set_ylabel('|Shift|/kappa')
        ax.set_title(f'Exp 4 – {pname.capitalize()} K=100')
        ax.legend()
    plt.tight_layout()
    plt.savefig('results/exp4_tightness.png', dpi=100)
    plt.close()

    print('\nExp 4 Summary (K=100):')
    print(summary[summary['K'] == 100].to_string(index=False))


if __name__ == '__main__':
    main()
