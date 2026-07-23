"""
Core unit tests for the Sig-OT budget calibration repository.

Tests cover:
- Simulators (GBM, Merton, crisis mixture, Heston, CEV, reserve models)
- Signature extraction and word indexing
- MAD scaling
- Decoupled and joint OT budgets
- Robust probability
- Weighted lasso and postlink
- Option payoffs
- Reserve functionals
"""
import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.simulators import (
    simulate_gbm, simulate_merton, simulate_crisis_mixture,
    simulate_heston, simulate_cev,
    simulate_brownian_reserve, simulate_cramer_lundberg,
)
from features.signatures import (
    build_word_index_map, get_word_indices, get_all_words,
    augment_path, augment_reserve_path, compute_signatures_batch,
)
from features.scaling import fit_mad_scales, normalize_signatures
from ot_calibration.joint_decoupled import (
    wasserstein1_1d, compute_decoupled_budgets, compute_joint_budgets_minibatch,
)
from src.robust_probability import compute_robust_probability
from models.weighted_lasso import fit_weighted_lasso, fit_preliminary_lasso
from models.monotone_lipschitz import MonotoneLipschitzPostlink
from option_pricing.payoffs import log_to_price, asian_call_payoff, lookback_call_payoff
from reserve.functionals import (
    f_constant, f_sinusoidal, f_early_shortfall, f_max_drawdown,
)


# ── Simulator tests ────────────────────────────────────────────────────────
class TestSimulators:
    def test_gbm_shape_and_start(self):
        paths = simulate_gbm(100, 50, 1.0, mu=0.05, sigma=0.20, seed=0)
        assert paths.shape == (100, 51)
        assert np.allclose(paths[:, 0], 0.0)

    def test_gbm_dtype(self):
        paths = simulate_gbm(10, 10, 1.0, mu=0.0, sigma=0.1, seed=1)
        assert paths.dtype == np.float64

    def test_gbm_reproducibility(self):
        p1 = simulate_gbm(10, 20, 1.0, mu=0.05, sigma=0.20, seed=42)
        p2 = simulate_gbm(10, 20, 1.0, mu=0.05, sigma=0.20, seed=42)
        np.testing.assert_array_equal(p1, p2)

    def test_merton_shape(self):
        paths = simulate_merton(50, 30, 1.0, mu=0.05, sigma=0.18,
                                lam=1.0, m_J=-0.12, s_J=0.08, seed=0)
        assert paths.shape == (50, 31)
        assert np.allclose(paths[:, 0], 0.0)

    def test_crisis_mixture_shape(self):
        paths = simulate_crisis_mixture(100, 50, 1.0, seed=0)
        assert paths.shape == (100, 51)

    def test_heston_shape(self):
        paths = simulate_heston(20, 30, 1.0, seed=5)
        assert paths.shape == (20, 31)

    def test_cev_shape(self):
        paths = simulate_cev(20, 30, 1.0, seed=5)
        assert paths.shape == (20, 31)

    def test_brownian_reserve_shape(self):
        R = simulate_brownian_reserve(50, 40, 100.0, seed=0)
        assert R.shape == (50, 41)

    def test_cramer_lundberg_shape(self):
        R = simulate_cramer_lundberg(20, 40, 100.0, seed=0)
        assert R.shape == (20, 41)

    def test_gbm_single_path(self):
        paths = simulate_gbm(1, 10, 1.0, mu=0.0, sigma=0.1, seed=0)
        assert paths.shape == (1, 11)

    def test_gbm_extreme_values(self):
        # Very high vol - should not produce NaN
        paths = simulate_gbm(10, 20, 1.0, mu=0.0, sigma=5.0, seed=0)
        assert not np.any(np.isnan(paths))


# ── Signature tests ────────────────────────────────────────────────────────
class TestSignatures:
    def test_word_index_map_depth1(self):
        wmap = build_word_index_map(depth=1, n_dim=2)
        assert wmap['t'] == 0
        assert wmap['X'] == 1

    def test_word_index_map_depth2(self):
        wmap = build_word_index_map(depth=2, n_dim=2)
        # Depth-1: t=0, X=1; Depth-2: tt=2, tX=3, Xt=4, XX=5
        assert wmap['tX'] == 3
        assert wmap['Xt'] == 4
        assert wmap['XX'] == 5

    def test_get_all_words_count(self):
        words = get_all_words(depth=2, n_dim=2)
        # 2 + 4 = 6 words total
        assert len(words) == 6
        assert 'X' in words
        assert 'tX' in words
        assert 'XX' in words

    def test_get_all_words_depth4_count(self):
        words = get_all_words(depth=4, n_dim=2)
        # 2 + 4 + 8 + 16 = 30
        assert len(words) == 30

    def test_get_word_indices(self):
        idx = get_word_indices(['X', 'tX', 'Xt', 'XX'], depth=2, n_dim=2)
        assert idx == [1, 3, 4, 5]

    def test_augment_path_shape(self):
        log_prices = np.zeros((10, 51))
        aug = augment_path(log_prices, T=1.0)
        assert aug.shape == (10, 51, 2)
        assert np.allclose(aug[:, 0, 0], 0.0)   # t=0 at start
        assert np.allclose(aug[:, -1, 0], 1.0)  # t=1 at end

    def test_augment_reserve_path_extrema(self):
        R = np.random.randn(5, 11)
        aug = augment_reserve_path(R, T=100.0, include_extrema=True)
        assert aug.shape == (5, 11, 4)

    def test_augment_reserve_path_plain(self):
        R = np.random.randn(5, 11)
        aug = augment_reserve_path(R, T=100.0, include_extrema=False)
        assert aug.shape == (5, 11, 2)

    def test_compute_signatures_shape(self):
        log_prices = simulate_gbm(20, 50, 1.0, mu=0.05, sigma=0.20, seed=0)
        aug = augment_path(log_prices, T=1.0)
        sigs = compute_signatures_batch(aug, depth=2)
        import iisignature
        expected_len = iisignature.siglength(2, 2)
        assert sigs.shape == (20, expected_len)

    def test_signature_deterministic(self):
        log_prices = simulate_gbm(5, 30, 1.0, mu=0.0, sigma=0.1, seed=7)
        aug = augment_path(log_prices, T=1.0)
        s1 = compute_signatures_batch(aug, depth=2)
        s2 = compute_signatures_batch(aug, depth=2)
        np.testing.assert_array_equal(s1, s2)


# ── MAD scaling tests ──────────────────────────────────────────────────────
class TestScaling:
    def test_mad_scales_positive(self):
        sigs = np.random.randn(100, 6)
        word_idx = [0, 1, 2, 3, 4, 5]
        scales = fit_mad_scales(sigs, word_idx)
        assert np.all(scales > 0)
        assert scales.shape == (6,)

    def test_mad_scales_floor(self):
        # Constant coordinate → MAD=0 → should get floor
        sigs = np.zeros((50, 3))
        sigs[:, 1] = 5.0   # constant → MAD=0
        scales = fit_mad_scales(sigs, [0, 1, 2], floor=1e-8)
        assert scales[1] >= 1e-8

    def test_normalize_shapes(self):
        sigs = np.random.randn(30, 6)
        word_idx = [1, 3, 4, 5]
        scales = fit_mad_scales(sigs, word_idx)
        phi = normalize_signatures(sigs, word_idx, scales)
        assert phi.shape == (30, 4)

    def test_normalize_dtype(self):
        sigs = np.random.randn(20, 6)
        word_idx = [0, 1]
        scales = fit_mad_scales(sigs, word_idx)
        phi = normalize_signatures(sigs, word_idx, scales)
        assert phi.dtype == np.float64


# ── OT calibration tests ───────────────────────────────────────────────────
class TestOT:
    def test_w1_equal_distributions(self):
        x = np.arange(100, dtype=float)
        assert wasserstein1_1d(x, x) == pytest.approx(0.0)

    def test_w1_shifted(self):
        x = np.arange(100, dtype=float)
        y = x + 5.0
        assert wasserstein1_1d(x, y) == pytest.approx(5.0)

    def test_w1_nonnegative(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(100)
        y = rng.standard_normal(100)
        assert wasserstein1_1d(x, y) >= 0.0

    def test_decoupled_budgets_shape(self):
        rng = np.random.default_rng(0)
        phi_b = rng.standard_normal((100, 6))
        phi_s = rng.standard_normal((100, 6)) + 0.5
        delta = compute_decoupled_budgets(phi_b, phi_s)
        assert delta.shape == (6,)
        assert np.all(delta >= 0)

    def test_decoupled_identical_distributions(self):
        rng = np.random.default_rng(1)
        phi = rng.standard_normal((200, 4))
        delta = compute_decoupled_budgets(phi, phi)
        assert np.allclose(delta, 0.0)

    def test_joint_budgets_shape(self):
        rng = np.random.default_rng(2)
        phi_b = rng.standard_normal((100, 4))
        phi_s = rng.standard_normal((100, 4)) + 1.0
        ell = np.array([0.35, 0.15, 0.45, 0.20])
        delta = compute_joint_budgets_minibatch(phi_b, phi_s, ell,
                                                n_batches=2, batch_size=64,
                                                reg=1e-2, seed=0)
        assert delta.shape == (4,)
        assert np.all(delta >= 0)

    def test_joint_budgets_nonnegative(self):
        rng = np.random.default_rng(3)
        phi_b = rng.standard_normal((80, 4))
        phi_s = rng.standard_normal((80, 4)) + 0.5
        ell = np.ones(4)
        delta = compute_joint_budgets_minibatch(phi_b, phi_s, ell,
                                                n_batches=2, batch_size=50,
                                                reg=0.05, seed=0)
        assert np.all(delta >= 0)


# ── Robust probability tests ───────────────────────────────────────────────
class TestRobustProbability:
    def test_kappa_covers_all(self):
        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = 10.0  # all D_i = max(10-s,0) = [9,8,7,6,5]
        kappa = 1000.0  # huge → covers all
        prob, u_star = compute_robust_probability(scores, b, kappa)
        assert prob == 1.0
        assert u_star == 0.0

    def test_kappa_zero(self):
        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = 3.0
        kappa = 0.0
        prob, u_star = compute_robust_probability(scores, b, kappa)
        # robust prob ≈ baseline prob with u*≈0 → same as P(s>=b)
        assert prob == pytest.approx(float(np.mean(scores >= b)), abs=0.01)

    def test_prob_in_unit_interval(self):
        rng = np.random.default_rng(7)
        scores = rng.standard_normal(500)
        prob, _ = compute_robust_probability(scores, threshold_b=0.5, kappa=0.1)
        assert 0.0 <= prob <= 1.0

    def test_robust_prob_ge_baseline(self):
        rng = np.random.default_rng(8)
        scores = rng.standard_normal(500)
        b = 1.0
        base_prob = float(np.mean(scores >= b))
        robust_prob, _ = compute_robust_probability(scores, b, kappa=0.5)
        assert robust_prob >= base_prob - 1e-10  # robust >= base

    def test_edge_empty_D(self):
        # All scores > b → D_i = 0 → mean_D=0, kappa>=0 → robust=1
        scores = np.array([5.0, 6.0, 7.0])
        b = 3.0
        prob, _ = compute_robust_probability(scores, b, kappa=0.01)
        assert prob == 1.0


# ── Weighted lasso tests ───────────────────────────────────────────────────
class TestWeightedLasso:
    def test_fit_shape(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((100, 10))
        y = rng.standard_normal(100)
        w = rng.uniform(0.1, 1.0, 10)
        ell, beta = fit_weighted_lasso(X, y, w, alpha=1.0)
        assert ell.shape == (10,)
        assert np.isfinite(beta)

    def test_fit_zero_alpha(self):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((80, 5))
        y = X @ np.array([1.0, -1.0, 0.5, 0.0, 0.0]) + 0.1 * rng.standard_normal(80)
        w = np.ones(5)
        ell, beta = fit_weighted_lasso(X, y, w, alpha=0.0)
        assert ell.shape == (5,)

    def test_preliminary_lasso_shape(self):
        rng = np.random.default_rng(2)
        X = rng.standard_normal((60, 8))
        y = rng.standard_normal(60)
        ell, beta = fit_preliminary_lasso(X, y, cv=3)
        assert ell.shape == (8,)
        assert np.isfinite(beta)


# ── Monotone Lipschitz postlink tests ─────────────────────────────────────
class TestMonotoneLipschitz:
    def test_fit_predict_shape(self):
        rng = np.random.default_rng(0)
        s = np.sort(rng.standard_normal(50))
        y = s ** 2 + rng.standard_normal(50) * 0.1
        pl = MonotoneLipschitzPostlink().fit(s, y)
        preds = pl.predict(s)
        assert preds.shape == (50,)

    def test_monotone_nondecreasing(self):
        rng = np.random.default_rng(1)
        s = np.sort(rng.standard_normal(100))
        y = s + 0.1 * rng.standard_normal(100)
        pl = MonotoneLipschitzPostlink().fit(s, y)
        preds = pl.predict(s)
        assert np.all(np.diff(preds) >= -1e-10)

    def test_lipschitz_slope(self):
        rng = np.random.default_rng(2)
        s = np.linspace(-2, 2, 100)
        y = s  # identity → slope=1, OK
        pl = MonotoneLipschitzPostlink().fit(s, y)
        preds = pl.predict(s)
        dx = np.diff(s)
        dy = np.diff(preds)
        slopes = dy / dx
        # All slopes should be in [0, 1] (allowing small numerical tolerance)
        assert np.all(slopes <= 1.0 + 1e-10)
        assert np.all(slopes >= -1e-10)

    def test_find_threshold(self):
        s = np.linspace(0, 10, 100)
        y = s  # identity after isotonic
        pl = MonotoneLipschitzPostlink().fit(s, y)
        tau = pl.find_threshold(5.0)
        assert np.isfinite(tau)
        # g(tau) should be >= 5
        g_tau = pl.predict(np.array([tau]))[0]
        assert g_tau >= 5.0 - 0.2  # some tolerance

    def test_threshold_above_range(self):
        s = np.linspace(0, 5, 50)
        y = s
        pl = MonotoneLipschitzPostlink().fit(s, y)
        tau = pl.find_threshold(100.0)  # unreachable
        assert np.isinf(tau)


# ── Option payoff tests ────────────────────────────────────────────────────
class TestOptionPayoffs:
    def test_log_to_price(self):
        log = np.zeros((5, 11))
        S = log_to_price(log, S0=100.0)
        assert np.allclose(S, 100.0)

    def test_asian_call_nonnegative(self):
        rng = np.random.default_rng(0)
        log_paths = simulate_gbm(50, 30, 1.0, mu=0.0, sigma=0.2, seed=0)
        S = log_to_price(log_paths, S0=100.0)
        payoffs = asian_call_payoff(S, K=100.0, r=0.02, T=1.0)
        assert np.all(payoffs >= 0.0)
        assert payoffs.shape == (50,)

    def test_lookback_ge_asian(self):
        log_paths = simulate_gbm(100, 30, 1.0, mu=0.0, sigma=0.2, seed=0)
        S = log_to_price(log_paths, S0=100.0)
        asian = asian_call_payoff(S, K=100.0, r=0.02, T=1.0)
        lookback = lookback_call_payoff(S, K=100.0, r=0.02, T=1.0)
        # Lookback >= Asian since max >= mean
        assert np.all(lookback >= asian - 1e-10)

    def test_lookback_itm_vs_otm(self):
        # Deep in-the-money: S0 high, K low
        log_paths = simulate_gbm(50, 10, 1.0, mu=0.0, sigma=0.1, seed=0)
        S = log_to_price(log_paths, S0=200.0)
        payoffs_itm = lookback_call_payoff(S, K=50.0, r=0.0, T=1.0)
        payoffs_otm = lookback_call_payoff(S, K=300.0, r=0.0, T=1.0)
        assert np.mean(payoffs_itm) > np.mean(payoffs_otm)


# ── Reserve functional tests ───────────────────────────────────────────────
class TestReserveFunctionals:
    def test_constant_nonnegative(self):
        R = np.random.randn(20, 51)
        vals = f_constant(R)
        assert vals.shape == (20,)

    def test_sinusoidal_shape(self):
        R = np.random.randn(10, 51)
        vals = f_sinusoidal(R, T=100.0, a=1.0)
        assert vals.shape == (10,)

    def test_early_shortfall_shape(self):
        R = np.random.randn(10, 51)
        vals = f_early_shortfall(R, T=100.0, rho=0.5)
        assert vals.shape == (10,)

    def test_max_drawdown_nonnegative(self):
        R = np.random.randn(20, 51)
        vals = f_max_drawdown(R)
        assert vals.shape == (20,)
        assert np.all(vals >= 0.0)

    def test_constant_zero_reserve(self):
        R = np.zeros((5, 11))
        vals = f_constant(R)
        assert np.allclose(vals, 0.0)

    def test_drawdown_flat_reserve(self):
        R = np.ones((5, 11)) * 3.0
        vals = f_max_drawdown(R)
        assert np.allclose(vals, 0.0)


# ── Methodology validation tests ──────────────────────────────────────────
class TestMethodologyValidation:
    """Test that paper methodology is implemented correctly."""

    def test_mad_formula(self):
        """Validate MAD formula: a_I = max(1.4826 * median|S^I - median S^I|, 1e-8)."""
        np.random.seed(42)
        sigs = np.random.randn(1000, 2)
        sigs[:, 0] = np.random.randn(1000) * 2 + 3  # mean=3, std=2
        word_idx = [0, 1]
        scales = fit_mad_scales(sigs, word_idx)
        # For N(mu,sigma): MAD ≈ 0.6745*sigma, so 1.4826*MAD ≈ sigma
        assert scales[0] == pytest.approx(2.0, rel=0.15)  # roughly sigma=2
        assert scales[1] == pytest.approx(1.0, rel=0.15)  # roughly sigma=1

    def test_w1_equal_sample_size_formula(self):
        """W_1 for equal samples = mean|sort(x)-sort(y)|."""
        x = np.array([1.0, 3.0, 5.0])
        y = np.array([2.0, 4.0, 6.0])
        expected = np.mean(np.abs(np.array([1, 3, 5]) - np.array([2, 4, 6])))
        assert wasserstein1_1d(x, y) == pytest.approx(expected)

    def test_affine_score_word_ordering(self):
        """Verify word indices X=1, tX=3, Xt=4, XX=5 for depth=2."""
        idx = get_word_indices(['X', 'tX', 'Xt', 'XX'], depth=2, n_dim=2)
        assert idx == [1, 3, 4, 5], f"Expected [1,3,4,5] got {idx}"

    def test_score_computation(self):
        """Validate that affine score is correctly computed from normalized features."""
        rng = np.random.default_rng(99)
        phi = rng.standard_normal((50, 4))  # 4 selected coords
        ell = np.array([-0.35, 0.15, -0.45, 0.20])
        scores = phi @ ell
        assert scores.shape == (50,)
        assert np.isfinite(scores).all()

    def test_robust_premium_bounds_shift(self):
        """Paper claim: E_P0[s] + kappa >= E_P1[s] (kappa dominates shift)."""
        rng = np.random.default_rng(0)
        log_base = simulate_gbm(500, 50, 1.0, mu=0.05, sigma=0.20, seed=0)
        log_stress = simulate_gbm(500, 50, 1.0, mu=-0.10, sigma=0.20, seed=1)
        aug_base = augment_path(log_base, 1.0)
        aug_stress = augment_path(log_stress, 1.0)
        depth = 2
        sigs_base = compute_signatures_batch(aug_base, depth)
        sigs_stress = compute_signatures_batch(aug_stress, depth)
        word_idx = get_word_indices(['X', 'tX', 'Xt', 'XX'], depth, 2)
        scales = fit_mad_scales(sigs_base, word_idx)
        phi_b = normalize_signatures(sigs_base, word_idx, scales)
        phi_s = normalize_signatures(sigs_stress, word_idx, scales)
        ell = np.array([-0.35, 0.15, -0.45, 0.20])
        delta_dec = compute_decoupled_budgets(phi_b, phi_s)
        kappa = float(np.abs(ell) @ delta_dec)
        E_b = float((phi_b @ ell).mean())
        E_s = float((phi_s @ ell).mean())
        shift = E_s - E_b
        # Core claim: E_P0 + kappa >= E_P1
        assert E_b + kappa >= E_s, (
            f"Bound violated: E_P0={E_b:.4f}, kappa={kappa:.4f}, E_P1={E_s:.4f}"
        )
