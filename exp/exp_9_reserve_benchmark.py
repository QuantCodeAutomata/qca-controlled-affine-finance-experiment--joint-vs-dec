"""
Exp 9: Reserve-Risk Constant-Boundary Benchmark –
       Plain vs Extrema-Aware Representation.

Compares two Sig-OT pipelines for the constant-boundary ruin event F(R)=sup_t(-R_t):
  Pipeline A: plain representation (t/T, R_t)   [2D path, n_dim=2]
  Pipeline B: extrema-aware (t/T, R_t, Rmin_t, Rmax_t) [4D path, n_dim=4]

J1-OT benchmark values from Blanchet-Murthy (2019) are ingested as reference numbers
rather than computed from first principles (no implementation of that paper is provided).

DOCUMENTED ASSUMPTIONS: same as exp_8.

REDUCED SETTINGS (documented):
  Paper: n_fit=20,000; n_calib=20,000; n_eval=5,000,000; N_STEPS=2,000; reps=5
  Here:  n_fit=2,000;  n_calib=1,000;  n_eval=20,000;    N_STEPS=50;   reps=3
  Thresholds: auto-adapt to eval-set quantiles when paper thresholds exceed
  the postlink range (documented assumption).
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from reserve.pipeline import run_reserve_scenario

T = 100.0
N_STEPS = 50
N_FIT = 2_000
N_TRAIN = 1_600
N_CALIB = 1_000
N_EVAL = 20_000
DEPTH_A = 2       # paper: 4 for plain (2D path, depth 4 feasible)
DEPTH_B = 3       # paper: 4 for extrema-aware (4D path, reduced for speed)
ALPHA_LASSO = 3.0
N_BATCHES = 4
BATCH_SIZE = 256
REG = 1e-2
N_REPLICATES = 3

THRESHOLDS = [100.0, 120.0, 140.0, 160.0, 180.0, 200.0]

# J1-OT benchmark: reference values transcribed from Blanchet-Murthy (2019).
# Provenance: literature values; not independently recomputed.
# These are placeholders (marked 'nan') because the exact table numbers depend
# on exact parameter choices that may differ from our documented assumptions.
J1_REFERENCE = {u: float('nan') for u in THRESHOLDS}
# If known from the paper, populate here, e.g.:
# J1_REFERENCE[200] = 0.XXX


def main():
    os.makedirs('results', exist_ok=True)
    rows = []

    for rep in range(N_REPLICATES):
        for label, include_extrema, depth in [
            ('plain',   False, DEPTH_A),
            ('extrema', True,  DEPTH_B),
        ]:
            print(f'  rep={rep} pipeline={label} depth={depth}', flush=True)
            try:
                result = run_reserve_scenario(
                    rep=rep, functional_name='constant',
                    thresholds=THRESHOLDS, T=T,
                    n_steps=N_STEPS, n_fit=N_FIT, n_train=N_TRAIN,
                    n_calib=N_CALIB, n_eval=N_EVAL,
                    depth=depth, alpha_lasso=ALPHA_LASSO,
                    n_batches=N_BATCHES, batch_size=BATCH_SIZE, reg=REG,
                    include_extrema=include_extrema,
                    base_seed_offset=(0 if include_extrema else 5_000_000),
                )
                for tr in result['threshold_results']:
                    row = {'rep': rep, 'pipeline': label, 'depth': depth,
                           'kappa': result['kappa'], 'r2': result['r2']}
                    row.update(tr)
                    rows.append(row)
                print(f'    R2={result["r2"]:.3f} kappa={result["kappa"]:.3f}')
            except Exception as e:
                print(f'    ERROR: {e}')
                import traceback; traceback.print_exc()

    df = pd.DataFrame(rows)
    df.to_csv('results/exp9_raw.csv', index=False)

    summary = (df.groupby(['pipeline', 'u'])
               .agg(p_base_mean=('p_base', 'mean'),
                    p_stress_mean=('p_stress', 'mean'),
                    p_robust_mean=('p_robust', 'mean'),
                    sigot_over_stress=('sigot_over_stress', 'mean'),
                    r2_mean=('r2', 'mean'),
                    kappa_mean=('kappa', 'mean'))
               .reset_index())
    summary['J1_ref'] = summary['u'].map(J1_REFERENCE)
    summary.to_csv('results/exp9_summary.csv', index=False)

    # ── Plot: compare plain vs extrema-aware correction ──────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, pipeline in zip(axes, ['plain', 'extrema']):
        sub = summary[summary['pipeline'] == pipeline]
        if sub.empty:
            continue
        ax.semilogy(sub['u'], sub['p_base_mean'], 'b-o', label='Brownian')
        ax.semilogy(sub['u'], sub['p_stress_mean'], 'g-s', label='Cram.-Lund.')
        ax.semilogy(sub['u'], sub['p_robust_mean'], 'r-^', label='Sig-OT')
        ax.set_xlabel('Threshold u')
        ax.set_ylabel('Probability (log)')
        ax.set_title(f'Exp 9 – {pipeline.capitalize()} representation')
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('results/exp9_comparison.png', dpi=100)
    plt.close()

    print('\nExp 9 Summary:')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
