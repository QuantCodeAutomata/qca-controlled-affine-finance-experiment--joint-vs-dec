# Sig-OT Budget Calibration: Controlled Affine Finance Experiments

Python reproduction of the paper's budget-calibration validation framework for **Signature
Optimal Transport (Sig-OT)**. The repository implements all nine experiments comparing
jointly certified coordinatewise Sig-OT budgets against decoupled Wasserstein-1 proxies
for fixed sparse affine signature scores, and extends the framework to option-pricing
surrogates and reserve-risk applications.

## Repository Structure

```
.
├── data/
│   └── simulators.py         # GBM, Merton, Heston, CEV, Regime, Brownian-reserve, CL
├── features/
│   ├── signatures.py         # iisignature wrapper, word-index map, path augmentation
│   └── scaling.py            # MAD-based baseline normalisation
├── ot_calibration/
│   └── joint_decoupled.py    # Decoupled W₁ proxy + mini-batch Sinkhorn joint OT
├── src/
│   └── robust_probability.py # Threshold-shift bisection for robust tail probabilities
├── models/
│   ├── weighted_lasso.py     # Budget-aware weighted Lasso (column-rescaling trick)
│   └── monotone_lipschitz.py # Monotone 1-Lipschitz postlink via isotonic + projection
├── option_pricing/
│   └── payoffs.py            # Asian-call and lookback-call discounted payoffs
├── reserve/
│   ├── functionals.py        # Constant-boundary, sinusoidal, early-shortfall, drawdown
│   └── pipeline.py           # Full reserve-risk Sig-OT pipeline
├── exp/
│   ├── exp_1_budget_calibration.py
│   ├── exp_2_robust_expectation.py
│   ├── exp_3_robust_probability.py
│   ├── exp_4_option_pricing.py
│   ├── exp_5_ablation.py
│   ├── exp_6_coverage_sweeps.py
│   ├── exp_7_pairwise_matrix.py
│   ├── exp_8_reserve_risk.py
│   └── exp_9_reserve_benchmark.py
├── tests/
│   └── test_core.py          # 60 unit + methodology-validation tests
└── results/
    ├── RESULTS.md            # Numerical summary of all experiments
    ├── exp{1-9}_*.csv        # Per-experiment summary CSVs
    └── exp{1-9}_*.png        # Figures
```

## Experiments

| ID | Title | Key Result |
|---|---|---|
| Exp 1 | Joint vs Decoupled Sig-OT Budget Calibration | Decoupled proxy ≈ joint budget for sparse scores |
| Exp 2 | Robust Expectation Bound | Shift/κ ∈ [0.60, 0.72]; bound satisfied 100 % |
| Exp 3 | Robust Tail Probability (threshold shift) | Robust ≥ Stress in all 60 cases |
| Exp 4 | Option Pricing Surrogates (Asian & Lookback) | R² 0.84–0.95; informative tightness |
| Exp 5 | Ablation: α and depth k (Lookback call) | k=4 optimal; α=1 best fit/robustness balance |
| Exp 6 | Coverage Geometry: Parametric Sweeps | Monotone radius profiles across model families |
| Exp 7 | Pairwise Coverage Matrix | GBM-vol maximally distant; CEV ≈ GBM |
| Exp 8 | Reserve Risk (Brownian vs Cramér-Lundberg) | Sig-OT corrects Brownian by up to 21× |
| Exp 9 | Reserve Benchmark: Plain vs Extrema-Aware Lift | Extrema-aware improves R² by 11.6 pp |

## Installation

```bash
pip install iisignature POT numpy scipy pandas scikit-learn matplotlib seaborn
```

All other dependencies (numpy, scipy, sklearn) are assumed to be present.

## Running Experiments

Run any single experiment:

```bash
python exp/exp_1_budget_calibration.py
python exp/exp_2_robust_expectation.py
# ... etc.
```

Run all in sequence (may take several hours for exp_8 and exp_9):

```bash
for i in 1 2 3 4 5 6 7 8 9; do
    python exp/exp_${i}_*.py
done
```

## Running Tests

```bash
pytest tests/test_core.py -v
```

Expected: **60 passed**.

## Key Methodology

1. **Path representation:** Time-augmented log-price `(t/T, Xₜ)` or lifted reserve
   `(t/T, Rₜ, R̲ₜ, R̄ₜ)`.
2. **Signatures:** Geometric signatures of piecewise-linear interpolation via
   [iisignature](https://github.com/bottler/iisignature), depth k ∈ {2,3,4,5,6}.
3. **MAD scaling:** Baseline-only robust normalisation `a_I = max(1.4826·MAD, 1e-8)`.
4. **Decoupled proxy:** 1-D Wasserstein-1 via sorted quantiles for each coordinate.
5. **Joint OT:** Entropic Sinkhorn (ε = 0.01) via [POT](https://pythonot.github.io/),
   16 mini-batches of 512 × 512, score-weighted pairwise cost.
6. **Weighted Lasso:** Budget-aware regularisation via column rescaling of normalised
   features; postlinked with a monotone 1-Lipschitz isotonic regressor.
7. **Threshold-shift formula:** Robust tail probability via bisection on the truncated
   empirical moment function h(u) = E[D·1_{D≤u}] = κ.

## Reproducibility Assumptions

- Pareto scale parameter for Cramér-Lundberg model: **1.0** (not stated in paper excerpt).
- J1-OT benchmark values (Exp 9): **not reproduced** from first principles; columns are NaN.
- Mini-batch OT aggregation: delta vectors are averaged over 16 independent 512×512
  sub-problems (documented approximation caveat).

## Citation

Reproduce the controlled affine validation from:

> *Sig-OT budget calibration for affine signature scores* (working paper / arxiv preprint).
> Controlled experiment tables: Table 1 (Exp 1), Table 2 (Exp 2), Table 3 (Exp 3),
> Table 4 (Exp 4), Tables 8–9 (Exp 5), Figures 1–2 (Exp 6), pairwise matrix (Exp 7),
> Table 6 (Exp 8), Table 7 (Exp 9).

---

<!-- qca-links:start -->
**Verdict:** partially reproduced ([full report](https://qca.limex.pro/file/019f8d8f-f7e2-7d93-a6f3-09c6e727fa76--model-risk-via-signature-induced-optimal-transport)) · **Paper:** [arXiv:2607.20343](https://arxiv.org/abs/2607.20343v1) · **More:** [Quant Finance Papers with Code](https://github.com/QuantCodeAutomata/quant-finance-papers-with-code)
<!-- qca-links:end -->

Generated by [QuantCode Automata](https://qca.limex.pro).
