"""
Exp 6: Coverage Geometry – Parametric Signature-Coverage Sweeps.

Computes decoupled coverage radii Delta_k(P0,Q) = sum_I delta_I^dec over
parameter sweeps within GBM, Merton, Heston, CEV, and mixture model families.
Produces Figure-1 (raw) and Figure-2 (normalized depth profiles) style outputs.

NOTE: Exact sweep ranges not specified in the paper. We use documented
standard choices.

REDUCED SETTINGS:
  Paper: 10,000 paths, 2,000 steps, 5 replicates
  Here:  2,000 paths, 100 steps, 3 replicates
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data.simulators import simulate_gbm, simulate_merton, simulate_heston, simulate_cev
from features.signatures import augment_path, compute_signatures_batch, get_all_words, get_word_indices
from features.scaling import fit_mad_scales, normalize_signatures
from ot_calibration.joint_decoupled import compute_decoupled_budgets

N_PATHS = 2_000
N_STEPS = 100
T = 1.0
N_REPLICATES = 3
DEPTHS = [2, 3, 4, 5, 6]
N_DIM = 2

# ── Sweep configs ───────────────────────────────────────────────
# Each family sweeps one stress parameter; baseline = GBM(0.05, 0.20)

MU_BASE, SIGMA_BASE = 0.05, 0.20

FAMILY_SWEEPS = {
    'gbm_vol': {
        'param_name': 'sigma',
        'param_values': [0.05, 0.10, 0.15, 0.25, 0.30, 0.40, 0.50],
        'type': 'gbm_vol',
    },
    'gbm_drift': {
        'param_name': 'mu',
        'param_values': [-0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30],
        'type': 'gbm_drift',
    },
    'merton_lam': {
        'param_name': 'lambda',
        'param_values': [0.0, 0.5, 1.0, 2.0, 3.0, 5.0],
        'type': 'merton_lam',
    },
    'cev_gamma': {
        'param_name': 'gamma',
        'param_values': [0.5, 0.7, 0.9, 1.1, 1.3, 1.5],
        'type': 'cev_gamma',
    },
    'mixture_weight': {
        'param_name': 'weight_stress',
        'param_values': [0.0, 0.05, 0.10, 0.15, 0.20, 0.30],
        'type': 'mixture_weight',
    },
}


def simulate_family(family_type, param_val, n, n_steps, T, seed):
    if family_type == 'gbm_vol':
        return simulate_gbm(n, n_steps, T, mu=MU_BASE, sigma=param_val, seed=seed)
    if family_type == 'gbm_drift':
        return simulate_gbm(n, n_steps, T, mu=param_val, sigma=SIGMA_BASE, seed=seed)
    if family_type == 'merton_lam':
        return simulate_merton(n, n_steps, T, mu=MU_BASE, sigma=SIGMA_BASE,
                               lam=param_val, m_J=-0.10, s_J=0.08, seed=seed)
    if family_type == 'cev_gamma':
        return simulate_cev(n, n_steps, T, mu=MU_BASE, sigma=SIGMA_BASE,
                            gamma=param_val, seed=seed)
    if family_type == 'mixture_weight':
        # (1-w)*GBM(0.05,0.20) + w*GBM(-0.20,0.40)
        rng = np.random.default_rng(seed)
        n_stress = rng.binomial(n, param_val)
        n_base_comp = n - n_stress
        log_base_comp = simulate_gbm(n_base_comp, n_steps, T,
                                     mu=MU_BASE, sigma=SIGMA_BASE, seed=seed + 1)
        log_stress_comp = simulate_gbm(n_stress, n_steps, T,
                                       mu=-0.20, sigma=0.40, seed=seed + 2)
        return np.vstack([log_base_comp, log_stress_comp])
    raise ValueError(family_type)


def compute_delta_sum(log_base, log_stress, depth):
    all_words = get_all_words(depth, N_DIM)
    word_idx = get_word_indices(all_words, depth, N_DIM)
    sig_base = compute_signatures_batch(augment_path(log_base, T), depth)
    sig_stress = compute_signatures_batch(augment_path(log_stress, T), depth)
    scales = fit_mad_scales(sig_base, word_idx)
    phi_base = normalize_signatures(sig_base, word_idx, scales)
    phi_stress = normalize_signatures(sig_stress, word_idx, scales)
    deltas = compute_decoupled_budgets(phi_base, phi_stress)
    return float(deltas.sum())


def main():
    os.makedirs('results', exist_ok=True)
    rows = []
    for fname, fcfg in FAMILY_SWEEPS.items():
        print(f'  Family: {fname}')
        for rep in range(N_REPLICATES):
            base_seed = rep * 900_000 + hash(fname) % 100_000
            log_base = simulate_gbm(N_PATHS, N_STEPS, T, mu=MU_BASE, sigma=SIGMA_BASE,
                                    seed=base_seed)
            for pval in fcfg['param_values']:
                log_stress = simulate_family(fcfg['type'], pval, N_PATHS, N_STEPS, T,
                                             seed=base_seed + int(pval * 100) + 1)
                for depth in DEPTHS:
                    delta = compute_delta_sum(log_base, log_stress, depth)
                    rows.append({
                        'family': fname, 'param_name': fcfg['param_name'],
                        'param_val': pval, 'depth': depth,
                        'replicate': rep, 'delta_raw': delta,
                    })
                    print(f'    rep={rep} param={pval:.2f} depth={depth}: Δ={delta:.4f}',
                          flush=True)

    df = pd.DataFrame(rows)
    df.to_csv('results/exp6_raw.csv', index=False)

    # Normalize within each family/depth/replicate
    max_per = df.groupby(['family', 'depth', 'replicate'])['delta_raw'].transform('max')
    df['delta_norm'] = df['delta_raw'] / max_per.clip(lower=1e-12)
    df.to_csv('results/exp6_normalized.csv', index=False)

    # ── Figure 1: Raw radius vs parameter for each family (depth=4) ──
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, (fname, fcfg) in enumerate(FAMILY_SWEEPS.items()):
        sub = df[(df['family'] == fname) & (df['depth'] == 4)]
        agg = sub.groupby('param_val').agg(
            delta_mean=('delta_raw', 'mean'), delta_std=('delta_raw', 'std')
        ).reset_index()
        axes[i].errorbar(agg['param_val'], agg['delta_mean'], yerr=agg['delta_std'],
                         marker='o', capsize=4)
        axes[i].set_xlabel(fcfg['param_name'])
        axes[i].set_ylabel('Δ_4(P0,Q)')
        axes[i].set_title(f'{fname}')
    axes[-1].set_visible(False)
    fig.suptitle('Exp 6 Fig.1 – Raw Coverage Radius (depth=4)')
    plt.tight_layout()
    plt.savefig('results/exp6_raw_radius.png', dpi=100)
    plt.close()

    # ── Figure 2: Normalized profiles across depths ──
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, (fname, _) in enumerate(FAMILY_SWEEPS.items()):
        ax = axes[i]
        sub = df[df['family'] == fname]
        for depth in DEPTHS:
            sub_d = sub[sub['depth'] == depth].groupby('param_val').agg(
                norm_mean=('delta_norm', 'mean'), norm_std=('delta_norm', 'std')
            ).reset_index()
            ax.errorbar(sub_d['param_val'], sub_d['norm_mean'], yerr=sub_d['norm_std'],
                        marker='o', label=f'k={depth}', capsize=4)
        ax.set_title(fname)
        ax.set_xlabel('Parameter')
        ax.set_ylabel('Normalized Δ_k')
        ax.legend(fontsize=6)
    axes[-1].set_visible(False)
    fig.suptitle('Exp 6 Fig.2 – Normalized Coverage Profiles')
    plt.tight_layout()
    plt.savefig('results/exp6_norm_profiles.png', dpi=100)
    plt.close()

    print('\nExp 6 complete. Results saved to results/exp6_*.csv and png.')


if __name__ == '__main__':
    main()
