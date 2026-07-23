"""
Exp 5: Lookback Call Ablation Study – Penalty alpha and Signature Depth k.

Protocol A: vary alpha in {0,1,2,3} at fixed depth k=4.
Protocol B: vary depth k in {2,3,4,5,6} at fixed alpha=1.

REDUCED SETTINGS (documented):
  Paper: 20,000 fitting / 500,000 eval; N_STEPS=2,000; N_REPLICATES=5
  Here:  2,000 fitting / 5,000 eval;   N_STEPS=100;   N_REPLICATES=3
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
from features.signatures import augment_path, compute_signatures_batch, get_all_words, get_word_indices
from features.scaling import fit_mad_scales, normalize_signatures
from ot_calibration.joint_decoupled import compute_joint_budgets_minibatch
from models.weighted_lasso import fit_weighted_lasso, fit_preliminary_lasso
from models.monotone_lipschitz import MonotoneLipschitzPostlink
from option_pricing.payoffs import log_to_price, lookback_call_payoff
from sklearn.metrics import r2_score

S0, T, R_F = 100.0, 1.0, 0.02
SIGMA0 = 0.20
STRESS_SIGMAS = [0.10, 0.15, 0.25, 0.30]
STRIKES = [95, 100, 105]
N_STEPS = 100
N_FIT = 2_000
N_TRAIN = 1_600
N_HOLD = 400
N_CALIB = 2_000
N_EVAL = 5_000
N_REPLICATES = 3
N_DIM = 2
N_BATCHES = 8
BATCH_SIZE = 256
REG = 1e-2

ALPHA_VALUES = [0, 1, 2, 3]
DEPTH_VALUES = [2, 3, 4, 5, 6]


def simulate_rn_gbm(n, n_steps, T, sigma, seed):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    drift = (R_F - 0.5 * sigma ** 2) * dt
    vol = sigma * np.sqrt(dt)
    increments = rng.normal(drift, vol, (n, n_steps))
    log_paths = np.zeros((n, n_steps + 1))
    log_paths[:, 1:] = np.cumsum(increments, axis=1)
    return log_paths


def run_one(rep, K, sigma_stress, depth, alpha, base_seed_offset=0):
    base_seed = rep * 700_000 + int(K) * 10_000 + int(sigma_stress * 1000) + base_seed_offset
    all_words = get_all_words(depth, N_DIM)
    word_idx = get_word_indices(all_words, depth, N_DIM)

    log_fit = simulate_rn_gbm(N_FIT, N_STEPS, T, SIGMA0, seed=base_seed)
    S_fit = log_to_price(log_fit, S0)
    targets_fit = lookback_call_payoff(S_fit, K, R_F, T)

    sig_fit = compute_signatures_batch(augment_path(log_fit, T), depth)
    scales = fit_mad_scales(sig_fit, word_idx)
    phi_fit = normalize_signatures(sig_fit, word_idx, scales)
    phi_train, phi_hold = phi_fit[:N_TRAIN], phi_fit[N_TRAIN:]
    y_train, y_hold = targets_fit[:N_TRAIN], targets_fit[N_TRAIN:]

    log_bc = simulate_rn_gbm(N_CALIB, N_STEPS, T, SIGMA0, seed=base_seed + 1)
    log_sc = simulate_rn_gbm(N_CALIB, N_STEPS, T, sigma_stress, seed=base_seed + 2)
    phi_bc = normalize_signatures(compute_signatures_batch(augment_path(log_bc, T), depth),
                                  word_idx, scales)
    phi_sc = normalize_signatures(compute_signatures_batch(augment_path(log_sc, T), depth),
                                  word_idx, scales)

    ell_pre, beta_pre = fit_preliminary_lasso(phi_train, y_train, cv=3)
    abs_ell_pre = np.abs(ell_pre)

    delta_joint = compute_joint_budgets_minibatch(
        phi_bc, phi_sc, abs_ell_pre,
        n_batches=N_BATCHES, batch_size=BATCH_SIZE, reg=REG, seed=base_seed + 3
    )

    ell_hat, beta_hat = fit_weighted_lasso(phi_train, y_train, delta_joint, alpha=float(alpha))
    kappa = float(np.abs(ell_hat) @ delta_joint)
    n_active = int(np.sum(np.abs(ell_hat) > 1e-10))

    s_train = phi_train @ ell_hat + beta_hat
    s_hold = phi_hold @ ell_hat + beta_hat
    postlink = MonotoneLipschitzPostlink().fit(s_train, y_train)
    g_hold = postlink.predict(s_hold)
    r2 = float(r2_score(y_hold, g_hold))

    log_be = simulate_rn_gbm(N_EVAL, N_STEPS, T, SIGMA0, seed=base_seed + 4)
    log_se = simulate_rn_gbm(N_EVAL, N_STEPS, T, sigma_stress, seed=base_seed + 5)
    F_base = lookback_call_payoff(log_to_price(log_be, S0), K, R_F, T)
    F_stress = lookback_call_payoff(log_to_price(log_se, S0), K, R_F, T)

    phi_be = normalize_signatures(compute_signatures_batch(augment_path(log_be, T), depth),
                                  word_idx, scales)
    G_base = postlink.predict(phi_be @ ell_hat + beta_hat)

    E_P0_F = float(F_base.mean())
    E_P1_F = float(F_stress.mean())
    shift = E_P1_F - E_P0_F
    robust = float(G_base.mean()) + kappa
    tightness = abs(shift) / kappa if kappa > 0 else float('nan')
    return r2, kappa, tightness, n_active


def main():
    os.makedirs('results', exist_ok=True)

    # ── Protocol A: vary alpha ──────────────────────────────────
    print('Protocol A: alpha ablation (depth=4 fixed)')
    rows_a = []
    for rep in range(N_REPLICATES):
        for K in STRIKES:
            for sig in STRESS_SIGMAS:
                for alpha in ALPHA_VALUES:
                    try:
                        r2, kappa, tight, n_act = run_one(rep, K, sig, depth=4, alpha=alpha)
                        rows_a.append({'replicate': rep, 'K': K, 'sigma_stress': sig,
                                       'alpha': alpha, 'r2': r2, 'kappa': kappa,
                                       'tightness': tight, 'n_active': n_act})
                        print(f'  A rep={rep} K={K} sig={sig} alpha={alpha}: R2={r2:.3f} tight={tight:.3f}')
                    except Exception as e:
                        print(f'  ERROR rep={rep} K={K} sig={sig} alpha={alpha}: {e}')

    df_a = pd.DataFrame(rows_a)
    df_a.to_csv('results/exp5a_raw.csv', index=False)
    sum_a = (df_a.groupby('alpha')
             .agg(r2_mean=('r2', 'mean'), r2_std=('r2', 'std'),
                  tightness_mean=('tightness', 'mean'), tightness_std=('tightness', 'std'),
                  n_active_mean=('n_active', 'mean'))
             .reset_index())
    sum_a.to_csv('results/exp5a_summary.csv', index=False)

    # ── Protocol B: vary depth ──────────────────────────────────
    print('Protocol B: depth ablation (alpha=1 fixed)')
    rows_b = []
    for rep in range(N_REPLICATES):
        for K in STRIKES:
            for sig in STRESS_SIGMAS:
                for depth in DEPTH_VALUES:
                    try:
                        r2, kappa, tight, n_act = run_one(rep, K, sig, depth=depth, alpha=1,
                                                          base_seed_offset=1_000_000)
                        rows_b.append({'replicate': rep, 'K': K, 'sigma_stress': sig,
                                       'depth': depth, 'r2': r2, 'kappa': kappa,
                                       'tightness': tight, 'n_active': n_act})
                        print(f'  B rep={rep} K={K} sig={sig} depth={depth}: R2={r2:.3f} tight={tight:.3f}')
                    except Exception as e:
                        print(f'  ERROR rep={rep} K={K} sig={sig} depth={depth}: {e}')

    df_b = pd.DataFrame(rows_b)
    df_b.to_csv('results/exp5b_raw.csv', index=False)
    sum_b = (df_b.groupby('depth')
             .agg(r2_mean=('r2', 'mean'), r2_std=('r2', 'std'),
                  tightness_mean=('tightness', 'mean'), tightness_std=('tightness', 'std'),
                  n_active_mean=('n_active', 'mean'))
             .reset_index())
    sum_b.to_csv('results/exp5b_summary.csv', index=False)

    # ── Plots ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.errorbar(sum_a['alpha'], sum_a['r2_mean'], yerr=sum_a['r2_std'], marker='o', label='R²')
    ax.set_xlabel('Alpha'); ax.set_ylabel('Holdout R²')
    ax.set_title('Exp 5A – Alpha ablation (lookback)'); ax.legend()

    ax2 = axes[0].twinx()
    ax2.errorbar(sum_a['alpha'], sum_a['tightness_mean'], yerr=sum_a['tightness_std'],
                 marker='s', color='red', label='|Shift|/kappa')
    ax2.set_ylabel('|Shift|/kappa', color='red')
    ax2.legend(loc='lower right')

    ax = axes[1]
    ax.errorbar(sum_b['depth'], sum_b['r2_mean'], yerr=sum_b['r2_std'], marker='o', label='R²')
    ax.set_xlabel('Depth k'); ax.set_ylabel('Holdout R²')
    ax.set_title('Exp 5B – Depth ablation (lookback)'); ax.legend()

    ax3 = axes[1].twinx()
    ax3.errorbar(sum_b['depth'], sum_b['tightness_mean'], yerr=sum_b['tightness_std'],
                 marker='s', color='red', label='|Shift|/kappa')
    ax3.set_ylabel('|Shift|/kappa', color='red')
    ax3.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig('results/exp5_ablation.png', dpi=100)
    plt.close()

    print('\nExp 5A Summary (alpha):')
    print(sum_a.to_string(index=False))
    print('\nExp 5B Summary (depth):')
    print(sum_b.to_string(index=False))


if __name__ == '__main__':
    main()
