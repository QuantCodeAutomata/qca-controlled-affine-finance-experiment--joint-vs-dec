"""
Exp 7: Heterogeneous Pairwise Signature-Coverage Matrix.

Computes pairwise decoupled coverage radii between a library of model families
{GBM, GBM-vol, Merton, CEV, Heston, Regime} and produces a heatmap.

Scaling convention: treat P (first model in pair) as baseline; fit MAD scales
on P sample; normalize both P and Q samples with those scales. This is
documented as the chosen pairwise convention.

REDUCED SETTINGS:
  Paper: 10,000 paths, 2,000 steps, 5 replicates
  Here:  2,000 paths, 100 steps, 3 replicates
"""
import os
import sys
import numpy as np
import pandas as pd
import seaborn as sns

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
DEPTHS = [2, 3, 4]

# ── Standard representative parameters (documented assumptions) ──
FAMILY_PARAMS = {
    'GBM':     {'type': 'gbm',     'mu': 0.05, 'sigma': 0.20},
    'GBM-vol': {'type': 'gbm',     'mu': 0.05, 'sigma': 0.40},   # doubled vol
    'Merton':  {'type': 'merton',  'mu': 0.05, 'sigma': 0.15,
                'lam': 1.0, 'm_J': -0.10, 's_J': 0.08},
    'CEV':     {'type': 'cev',     'mu': 0.05, 'sigma': 0.20, 'gamma': 0.7},
    'Heston':  {'type': 'heston',  'mu': 0.05, 'kappa_h': 2.0, 'theta': 0.04,
                'xi': 0.3, 'rho_h': -0.7, 'v0': 0.04},
    'Regime':  {'type': 'mixture', 'mu': 0.05, 'sigma': 0.20},
}
FAMILY_NAMES = list(FAMILY_PARAMS.keys())
N_DIM = 2


def simulate_model(cfg, n, n_steps, T, seed):
    t = cfg['type']
    if t == 'gbm':
        return simulate_gbm(n, n_steps, T, mu=cfg['mu'], sigma=cfg['sigma'], seed=seed)
    if t == 'merton':
        return simulate_merton(n, n_steps, T, mu=cfg['mu'], sigma=cfg['sigma'],
                               lam=cfg['lam'], m_J=cfg['m_J'], s_J=cfg['s_J'], seed=seed)
    if t == 'cev':
        return simulate_cev(n, n_steps, T, mu=cfg['mu'], sigma=cfg['sigma'],
                            gamma=cfg['gamma'], seed=seed)
    if t == 'heston':
        return simulate_heston(n, n_steps, T, mu=cfg['mu'],
                               kappa=cfg['kappa_h'], theta=cfg['theta'],
                               xi=cfg['xi'], rho=cfg['rho_h'], V0=cfg['v0'], seed=seed)
    if t == 'mixture':
        # 0.9 * GBM(0.05,0.20) + 0.10 * GBM(-0.20,0.40)
        rng = np.random.default_rng(seed)
        n_s = int(0.10 * n)
        n_b = n - n_s
        L1 = simulate_gbm(n_b, n_steps, T, mu=0.05, sigma=0.20, seed=seed + 1)
        L2 = simulate_gbm(n_s, n_steps, T, mu=-0.20, sigma=0.40, seed=seed + 2)
        idx = rng.permutation(n)
        paths = np.vstack([L1, L2])
        return paths[idx]
    raise ValueError(t)


def pairwise_delta(log_P, log_Q, depth):
    all_words = get_all_words(depth, N_DIM)
    word_idx = get_word_indices(all_words, depth, N_DIM)
    sig_P = compute_signatures_batch(augment_path(log_P, T), depth)
    sig_Q = compute_signatures_batch(augment_path(log_Q, T), depth)
    scales = fit_mad_scales(sig_P, word_idx)
    phi_P = normalize_signatures(sig_P, word_idx, scales)
    phi_Q = normalize_signatures(sig_Q, word_idx, scales)
    deltas = compute_decoupled_budgets(phi_P, phi_Q)
    return float(deltas.sum())


def main():
    os.makedirs('results', exist_ok=True)
    rows = []
    n_fam = len(FAMILY_NAMES)
    for rep in range(N_REPLICATES):
        base_seed = rep * 1_200_000
        # Pre-simulate each family once per replicate
        paths = {}
        for fname, fcfg in FAMILY_PARAMS.items():
            s = base_seed + FAMILY_NAMES.index(fname) * 50_000
            paths[fname] = simulate_model(fcfg, N_PATHS, N_STEPS, T, seed=s)

        for i, fP in enumerate(FAMILY_NAMES):
            for j, fQ in enumerate(FAMILY_NAMES):
                for depth in DEPTHS:
                    d = pairwise_delta(paths[fP], paths[fQ], depth)
                    rows.append({'replicate': rep, 'P': fP, 'Q': fQ,
                                 'depth': depth, 'delta': d})
                print(f'  rep={rep} ({fP},{fQ}): done', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv('results/exp7_raw.csv', index=False)

    # ── Produce heatmaps for each depth ──
    for depth in DEPTHS:
        sub = df[df['depth'] == depth].groupby(['P', 'Q'])['delta'].mean().reset_index()
        mat = sub.pivot(index='P', columns='Q', values='delta')
        mat = mat.reindex(index=FAMILY_NAMES, columns=FAMILY_NAMES)
        mat_std = (df[df['depth'] == depth].groupby(['P', 'Q'])['delta']
                   .std().reset_index()
                   .pivot(index='P', columns='Q', values='delta')
                   .reindex(index=FAMILY_NAMES, columns=FAMILY_NAMES))

        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(mat, annot=True, fmt='.2f', ax=ax, cmap='YlOrRd')
        ax.set_title(f'Exp 7 – Pairwise Coverage Δ_{depth}')
        plt.tight_layout()
        plt.savefig(f'results/exp7_pairwise_k{depth}.png', dpi=100)
        plt.close()

        mat.to_csv(f'results/exp7_matrix_k{depth}.csv')

    print('\nExp 7 complete. Heatmaps saved.')


if __name__ == '__main__':
    main()
