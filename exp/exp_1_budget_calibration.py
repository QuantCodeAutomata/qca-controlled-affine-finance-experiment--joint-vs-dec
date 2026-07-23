"""
Exp 1: Controlled Affine Finance – Joint vs Decoupled Sig-OT Budget Calibration.

Compares jointly certified coordinatewise Sig-OT budgets (from one common
coupling) against the cheaper decoupled coordinatewise W_1 proxy, for a fixed
sparse affine signature score s_risk.

REDUCED SETTINGS (documented):
  Paper: N_PATHS=20,000, N_STEPS=2,000, N_REPLICATES=5
  Here:  N_PATHS=2,000,  N_STEPS=200,  N_REPLICATES=3
  OT: paper uses 512x512 batches x 16; here 256x256 x 8.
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
from ot_calibration.joint_decoupled import (
    compute_decoupled_budgets, compute_joint_budgets_minibatch
)

# ──────────────────────────────────────────────
# Experiment parameters (reduced for feasibility)
# ──────────────────────────────────────────────
N_PATHS = 2_000        # paper: 20,000
N_STEPS = 200          # paper: 2,000
T = 1.0
N_REPLICATES = 3       # paper: 5
DEPTH = 2
N_DIM = 2

# Fixed sparse affine score: W = {X, tX, Xt, XX}
WORDS = ['X', 'tX', 'Xt', 'XX']
ELL = np.array([-0.35, 0.15, -0.45, 0.20], dtype=np.float64)

# OT mini-batch settings (reduced from paper)
N_BATCHES = 8          # paper: 16
BATCH_SIZE = 256       # paper: 512
REG = 1e-2

STRESS_LAWS = [
    ('adverse_drift',  {'type': 'gbm',     'mu': -0.10, 'sigma': 0.20}),
    ('elevated_vol',   {'type': 'gbm',     'mu':  0.05, 'sigma': 0.40}),
    ('merton',         {'type': 'merton',  'mu':  0.05, 'sigma': 0.18,
                        'lam': 1.0, 'm_J': -0.12, 's_J': 0.08}),
    ('crisis_mixture', {'type': 'mixture'}),
]


def _simulate_stress(cfg: dict, n: int, n_steps: int, T: float, seed: int) -> np.ndarray:
    if cfg['type'] == 'gbm':
        return simulate_gbm(n, n_steps, T, mu=cfg['mu'], sigma=cfg['sigma'], seed=seed)
    if cfg['type'] == 'merton':
        return simulate_merton(n, n_steps, T, mu=cfg['mu'], sigma=cfg['sigma'],
                               lam=cfg['lam'], m_J=cfg['m_J'], s_J=cfg['s_J'], seed=seed)
    if cfg['type'] == 'mixture':
        return simulate_crisis_mixture(n, n_steps, T, seed=seed)
    raise ValueError(cfg['type'])


def run_single(replicate: int, stress_name: str, stress_cfg: dict) -> dict:
    """Run one replicate for one stress law."""
    base_seed = replicate * 100_000

    log_base = simulate_gbm(N_PATHS, N_STEPS, T, mu=0.05, sigma=0.20, seed=base_seed)
    log_stress = _simulate_stress(stress_cfg, N_PATHS, N_STEPS, T, seed=base_seed + 1)

    aug_base = augment_path(log_base, T)
    aug_stress = augment_path(log_stress, T)

    sig_base = compute_signatures_batch(aug_base, DEPTH)
    sig_stress = compute_signatures_batch(aug_stress, DEPTH)

    word_idx = get_word_indices(WORDS, DEPTH, N_DIM)
    scales = fit_mad_scales(sig_base, word_idx)

    phi_base = normalize_signatures(sig_base, word_idx, scales)
    phi_stress = normalize_signatures(sig_stress, word_idx, scales)

    delta_dec = compute_decoupled_budgets(phi_base, phi_stress)
    delta_joint = compute_joint_budgets_minibatch(
        phi_base, phi_stress, ELL,
        n_batches=N_BATCHES, batch_size=BATCH_SIZE, reg=REG, seed=base_seed + 2
    )

    abs_ell = np.abs(ELL)
    return {
        'replicate': replicate,
        'stress_law': stress_name,
        'delta_dec': delta_dec.tolist(),
        'delta_joint': delta_joint.tolist(),
        'norm1_dec': float(delta_dec.sum()),
        'norm1_joint': float(delta_joint.sum()),
        'kappa_dec': float(abs_ell @ delta_dec),
        'kappa_joint': float(abs_ell @ delta_joint),
    }


def main() -> None:
    os.makedirs('results', exist_ok=True)
    rows = []
    for rep in range(N_REPLICATES):
        print(f'  Replicate {rep + 1}/{N_REPLICATES}')
        for sname, scfg in STRESS_LAWS:
            print(f'    {sname}', flush=True)
            r = run_single(rep, sname, scfg)
            rows.append({k: v for k, v in r.items() if k not in ('delta_dec', 'delta_joint')})

    df = pd.DataFrame(rows)
    df.to_csv('results/exp1_raw.csv', index=False)

    summary = (df.groupby('stress_law')
               .agg(norm1_dec_mean=('norm1_dec', 'mean'),
                    norm1_dec_std=('norm1_dec', 'std'),
                    norm1_joint_mean=('norm1_joint', 'mean'),
                    norm1_joint_std=('norm1_joint', 'std'),
                    kappa_dec_mean=('kappa_dec', 'mean'),
                    kappa_dec_std=('kappa_dec', 'std'),
                    kappa_joint_mean=('kappa_joint', 'mean'),
                    kappa_joint_std=('kappa_joint', 'std'))
               .reset_index())
    summary.to_csv('results/exp1_summary.csv', index=False)

    # Bar chart: kappa_dec vs kappa_joint per stress law
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(summary))
    w = 0.35
    ax.bar(x - w / 2, summary['kappa_dec_mean'], w, yerr=summary['kappa_dec_std'],
           label='kappa_dec', capsize=4)
    ax.bar(x + w / 2, summary['kappa_joint_mean'], w, yerr=summary['kappa_joint_std'],
           label='kappa_joint', capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(summary['stress_law'], rotation=15)
    ax.set_ylabel('Effective budget kappa')
    ax.set_title('Exp 1 – kappa: decoupled vs joint')
    ax.legend()
    plt.tight_layout()
    plt.savefig('results/exp1_kappa_comparison.png', dpi=100)
    plt.close()

    print('\nExp 1 Summary:')
    print(summary.to_string(index=False))
    print('\nResults saved to results/exp1_*.csv and results/exp1_kappa_comparison.png')


if __name__ == '__main__':
    main()
