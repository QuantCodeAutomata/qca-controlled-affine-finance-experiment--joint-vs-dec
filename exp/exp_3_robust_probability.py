"""
Exp 3: Robust Probability for Affine Signature Tail Events.

Computes threshold-shift Sig-OT robust probabilities for tail event {s_tail >= b}
and verifies robust_prob >= stress_prob >> base_prob for high thresholds.

Words used: {Xt, Xtt, XXt, XXXt}, depth 4.

REDUCED SETTINGS:
  Paper calibration: 20,000; evaluation: 3,000,000
  Here  calibration:  2,000; evaluation:   20,000
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data.simulators import simulate_gbm, simulate_merton, simulate_crisis_mixture
from features.signatures import augment_path, compute_signatures_batch, get_word_indices
from features.scaling import fit_mad_scales, normalize_signatures
from ot_calibration.joint_decoupled import compute_joint_budgets_minibatch
from src.robust_probability import compute_robust_probability

N_PATHS_CALIB = 2_000
N_PATHS_EVAL = 20_000      # paper: 3,000,000
N_STEPS = 200              # paper: 2,000
T = 1.0
N_REPLICATES = 3           # paper: 5
DEPTH = 4
N_DIM = 2

WORDS = ['Xt', 'Xtt', 'XXt', 'XXXt']
ELL = np.array([-0.25, -0.20, 0.20, -0.35], dtype=np.float64)
THRESHOLDS = [20.0, 30.0, 40.0]

N_BATCHES = 8
BATCH_SIZE = 256
REG = 1e-2

STRESS_LAWS = [
    ('adverse_drift',  {'type': 'gbm',     'mu': -0.10, 'sigma': 0.20}),
    ('elevated_vol',   {'type': 'gbm',     'mu':  0.05, 'sigma': 0.40}),
    ('merton',         {'type': 'merton',  'mu':  0.05, 'sigma': 0.18,
                        'lam': 1.0, 'm_J': -0.12, 's_J': 0.08}),
    ('crisis_mixture', {'type': 'mixture'}),
]


def _simulate(cfg, n, n_steps, T, seed):
    if cfg['type'] == 'gbm':
        return simulate_gbm(n, n_steps, T, mu=cfg['mu'], sigma=cfg['sigma'], seed=seed)
    if cfg['type'] == 'merton':
        return simulate_merton(n, n_steps, T, mu=cfg['mu'], sigma=cfg['sigma'],
                               lam=cfg['lam'], m_J=cfg['m_J'], s_J=cfg['s_J'], seed=seed)
    if cfg['type'] == 'mixture':
        return simulate_crisis_mixture(n, n_steps, T, seed=seed)
    raise ValueError(cfg['type'])


def score_paths(phi):
    return phi @ ELL


def run_single(rep, stress_name, stress_cfg):
    base_seed = rep * 300_000
    word_idx = get_word_indices(WORDS, DEPTH, N_DIM)

    # ── Calibration ──
    log_bc = simulate_gbm(N_PATHS_CALIB, N_STEPS, T, mu=0.05, sigma=0.20, seed=base_seed)
    log_sc = _simulate(stress_cfg, N_PATHS_CALIB, N_STEPS, T, seed=base_seed + 1)
    scales = fit_mad_scales(
        compute_signatures_batch(augment_path(log_bc, T), DEPTH), word_idx
    )
    phi_bc = normalize_signatures(
        compute_signatures_batch(augment_path(log_bc, T), DEPTH), word_idx, scales
    )
    phi_sc = normalize_signatures(
        compute_signatures_batch(augment_path(log_sc, T), DEPTH), word_idx, scales
    )
    delta_joint = compute_joint_budgets_minibatch(
        phi_bc, phi_sc, ELL, n_batches=N_BATCHES,
        batch_size=BATCH_SIZE, reg=REG, seed=base_seed + 2
    )
    kappa = float(np.abs(ELL) @ delta_joint)

    # ── Evaluation ──
    log_be = simulate_gbm(N_PATHS_EVAL, N_STEPS, T, mu=0.05, sigma=0.20, seed=base_seed + 3)
    log_se = _simulate(stress_cfg, N_PATHS_EVAL, N_STEPS, T, seed=base_seed + 4)
    phi_be = normalize_signatures(
        compute_signatures_batch(augment_path(log_be, T), DEPTH), word_idx, scales
    )
    phi_se = normalize_signatures(
        compute_signatures_batch(augment_path(log_se, T), DEPTH), word_idx, scales
    )
    s_base = score_paths(phi_be)
    s_stress = score_paths(phi_se)

    results = []
    for b in THRESHOLDS:
        p_base = float(np.mean(s_base >= b))
        p_stress = float(np.mean(s_stress >= b))
        p_robust, u_star = compute_robust_probability(s_base, float(b), kappa)
        results.append({
            'replicate': rep, 'stress_law': stress_name,
            'threshold': b, 'p_base': p_base, 'p_stress': p_stress,
            'p_robust': p_robust, 'kappa': kappa, 'u_star': u_star,
            'robust_ge_stress': int(p_robust >= p_stress - 1e-10),
            'stress_base_ratio': p_stress / p_base if p_base > 0 else float('nan'),
            'robust_stress_ratio': p_robust / p_stress if p_stress > 0 else float('nan'),
        })
    return results


def main():
    os.makedirs('results', exist_ok=True)
    rows = []
    for rep in range(N_REPLICATES):
        print(f'  Replicate {rep + 1}/{N_REPLICATES}')
        for sname, scfg in STRESS_LAWS:
            print(f'    {sname}', flush=True)
            rows.extend(run_single(rep, sname, scfg))
    df = pd.DataFrame(rows)
    df.to_csv('results/exp3_raw.csv', index=False)

    summary = (df.groupby(['stress_law', 'threshold'])
               .agg(p_base_mean=('p_base', 'mean'),
                    p_stress_mean=('p_stress', 'mean'),
                    p_robust_mean=('p_robust', 'mean'),
                    kappa_mean=('kappa', 'mean'),
                    u_star_mean=('u_star', 'mean'),
                    robust_ge_stress=('robust_ge_stress', 'mean'))
               .reset_index())
    summary.to_csv('results/exp3_summary.csv', index=False)

    # Plot for elevated_vol (most dramatic case)
    ev = summary[summary['stress_law'] == 'elevated_vol'].copy()
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.25
    x = np.arange(len(ev))
    ax.bar(x - w, ev['p_base_mean'], w, label='Baseline')
    ax.bar(x, ev['p_stress_mean'], w, label='Stress')
    ax.bar(x + w, ev['p_robust_mean'], w, label='Robust')
    ax.set_xticks(x)
    ax.set_xticklabels([f'b={int(b)}' for b in ev['threshold']])
    ax.set_ylabel('Probability')
    ax.set_title('Exp 3 – Robust Probabilities (elevated volatility)')
    ax.legend()
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('results/exp3_prob_comparison.png', dpi=100)
    plt.close()

    print('\nExp 3 Summary:')
    print(summary.to_string(index=False))
    print('\nResults saved to results/exp3_*.csv')


if __name__ == '__main__':
    main()
