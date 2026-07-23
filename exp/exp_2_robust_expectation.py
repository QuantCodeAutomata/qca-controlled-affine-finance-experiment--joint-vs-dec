"""
Exp 2: Robust Expectation Bound for Fixed Sparse Affine Signature Score.

Verifies that E_P0[s_risk] + kappa >= E_P1[s_risk] across stress laws,
i.e. the relaxed Sig-OT premium is informative and dominates the empirical shift.

REDUCED SETTINGS:
  Paper calibration: 20,000 paths; evaluation: 500,000
  Here  calibration:  2,000 paths; evaluation:   5,000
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

N_PATHS_CALIB = 2_000
N_PATHS_EVAL = 5_000
N_STEPS = 200
T = 1.0
N_REPLICATES = 3
DEPTH = 2
N_DIM = 2
WORDS = ['X', 'tX', 'Xt', 'XX']
ELL = np.array([-0.35, 0.15, -0.45, 0.20], dtype=np.float64)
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


def _simulate(cfg: dict, n: int, n_steps: int, T: float, seed: int) -> np.ndarray:
    if cfg['type'] == 'gbm':
        return simulate_gbm(n, n_steps, T, mu=cfg['mu'], sigma=cfg['sigma'], seed=seed)
    if cfg['type'] == 'merton':
        return simulate_merton(n, n_steps, T, mu=cfg['mu'], sigma=cfg['sigma'],
                               lam=cfg['lam'], m_J=cfg['m_J'], s_J=cfg['s_J'], seed=seed)
    if cfg['type'] == 'mixture':
        return simulate_crisis_mixture(n, n_steps, T, seed=seed)
    raise ValueError(cfg['type'])


def score_paths(phi: np.ndarray) -> np.ndarray:
    """Evaluate affine score: s_risk = sum_I ell_I * phi_I (no intercept)."""
    return phi @ ELL


def run_single(rep: int, stress_name: str, stress_cfg: dict) -> dict:
    base_seed = rep * 200_000
    # ── Calibration sample ──
    log_bc = simulate_gbm(N_PATHS_CALIB, N_STEPS, T, mu=0.05, sigma=0.20, seed=base_seed)
    log_sc = _simulate(stress_cfg, N_PATHS_CALIB, N_STEPS, T, seed=base_seed + 1)
    aug_bc = augment_path(log_bc, T)
    aug_sc = augment_path(log_sc, T)
    sig_bc = compute_signatures_batch(aug_bc, DEPTH)
    sig_sc = compute_signatures_batch(aug_sc, DEPTH)
    word_idx = get_word_indices(WORDS, DEPTH, N_DIM)
    scales = fit_mad_scales(sig_bc, word_idx)
    phi_bc = normalize_signatures(sig_bc, word_idx, scales)
    phi_sc = normalize_signatures(sig_sc, word_idx, scales)

    delta_joint = compute_joint_budgets_minibatch(
        phi_bc, phi_sc, ELL,
        n_batches=N_BATCHES, batch_size=BATCH_SIZE, reg=REG, seed=base_seed + 2
    )
    kappa = float(np.abs(ELL) @ delta_joint)

    # ── Evaluation sample ──
    log_be = simulate_gbm(N_PATHS_EVAL, N_STEPS, T, mu=0.05, sigma=0.20, seed=base_seed + 3)
    log_se = _simulate(stress_cfg, N_PATHS_EVAL, N_STEPS, T, seed=base_seed + 4)
    aug_be = augment_path(log_be, T)
    aug_se = augment_path(log_se, T)
    sig_be = compute_signatures_batch(aug_be, DEPTH)
    sig_se = compute_signatures_batch(aug_se, DEPTH)
    phi_be = normalize_signatures(sig_be, word_idx, scales)
    phi_se = normalize_signatures(sig_se, word_idx, scales)

    s_base = score_paths(phi_be)
    s_stress = score_paths(phi_se)
    E_base = float(s_base.mean())
    E_stress = float(s_stress.mean())
    shift = E_stress - E_base
    robust = E_base + kappa
    within = int(E_stress <= robust + 1e-10)

    return {
        'replicate': rep, 'stress_law': stress_name,
        'E_base': E_base, 'E_stress': E_stress,
        'shift': shift, 'kappa': kappa, 'robust': robust,
        'shift_over_kappa': shift / kappa if kappa > 0 else float('nan'),
        'bound_satisfied': within,
    }


def main() -> None:
    os.makedirs('results', exist_ok=True)
    rows = []
    for rep in range(N_REPLICATES):
        print(f'  Replicate {rep + 1}/{N_REPLICATES}')
        for sname, scfg in STRESS_LAWS:
            print(f'    {sname}', flush=True)
            rows.append(run_single(rep, sname, scfg))
    df = pd.DataFrame(rows)
    df.to_csv('results/exp2_raw.csv', index=False)

    summary = (df.groupby('stress_law')
               .agg(E_base_mean=('E_base', 'mean'),
                    E_stress_mean=('E_stress', 'mean'),
                    shift_mean=('shift', 'mean'),
                    shift_std=('shift', 'std'),
                    kappa_mean=('kappa', 'mean'),
                    kappa_std=('kappa', 'std'),
                    shift_over_kappa_mean=('shift_over_kappa', 'mean'),
                    bound_satisfied=('bound_satisfied', 'mean'))
               .reset_index())
    summary.to_csv('results/exp2_summary.csv', index=False)

    # Plot shift vs kappa
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(summary))
    w = 0.35
    ax.bar(x - w / 2, summary['shift_mean'], w, label='Empirical Shift')
    ax.bar(x + w / 2, summary['kappa_mean'], w, label='kappa (budget)')
    ax.set_xticks(x)
    ax.set_xticklabels(summary['stress_law'], rotation=15)
    ax.set_ylabel('Value')
    ax.set_title('Exp 2 – Empirical Shift vs Robust Budget kappa')
    ax.legend()
    plt.tight_layout()
    plt.savefig('results/exp2_shift_vs_kappa.png', dpi=100)
    plt.close()

    print('\nExp 2 Summary:')
    print(summary.to_string(index=False))
    print('\nResults saved to results/exp2_*.csv')


if __name__ == '__main__':
    main()
