"""Unit tests for nonconform.diagnostics and internal diagnostic primitives."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import NotFittedError

from nonconform import (
    ConformalDetector,
    CrossValidation,
    DerandomizedSplits,
    Empirical,
    Probabilistic,
    Split,
    logistic_weight_estimator,
)
from nonconform._internal.diagnostics import (
    bh_min_feasible_rank,
    compute_score_tail_metrics,
    conditional_p_grid,
    exact_bh_power_ceiling,
    weighted_weight_diagnostics,
)
from nonconform._internal.p_value_selection import (
    warn_derandomized_no_discoveries,
    warn_weighted_no_discoveries,
)
from nonconform.diagnostics import (
    AlternativeOutcome,
    BottleneckDiagnostics,
    SetupDiagnostics,
    diagnose_bottleneck,
    diagnose_setup,
    min_calibration_size,
    power_ceiling,
)
from nonconform.enums import Pruning
from nonconform.fdr import FPRCertificate
from nonconform.scoring import ConditionalEmpirical


class _FirstColDetector(BaseEstimator):
    """Deterministic scoring detector returning the first column as anomaly score."""

    def fit(self, x, y=None):
        self.fitted_ = True
        return self

    def decision_function(self, x):
        return np.asarray(x, dtype=float)[:, 0]


class _ClippedDetector(BaseEstimator):
    """Detector with a hard upper score ceiling creating top-end ties."""

    def __init__(self, cap: float = 1.0) -> None:
        self.cap = cap

    def fit(self, x, y=None):
        self.fitted_ = True
        return self

    def decision_function(self, x):
        return np.minimum(np.asarray(x, dtype=float)[:, 0], self.cap)


class _InvertedDetector(BaseEstimator):
    """Detector whose scores are negated (wrong polarity)."""

    def fit(self, x, y=None):
        self.fitted_ = True
        return self

    def decision_function(self, x):
        return -np.asarray(x, dtype=float)[:, 0]


class _WeightShiftDetector(BaseEstimator):
    """Deterministic detector returning norm of features."""

    def fit(self, x, y=None):
        self.fitted_ = True
        return self

    def decision_function(self, x):
        return np.linalg.norm(np.asarray(x, dtype=float), axis=1)


# ---------------------------------------------------------------------------
# power_ceiling and min_calibration_size: paper reference values & exactness
# ---------------------------------------------------------------------------


def test_power_ceiling_matches_paper_reference_values():
    """Verify numerical examples from Hennhöfer & Preisach (arXiv:2603.23205v2)."""
    c_1000 = power_ceiling(1000, 1000, 5, 0.10)
    c_1100 = power_ceiling(1100, 1000, 5, 0.10)
    assert c_1000 == pytest.approx(0.031, abs=1e-3)
    assert c_1100 == pytest.approx(0.024, abs=1e-3)
    # Non-monotonicity: adding calibration points can temporarily lower the ceiling.
    assert c_1000 > c_1100
    assert power_ceiling(1999, 1000, 5, 0.10) == 1.0

    assert power_ceiling(100, 100, 5, 0.10) == pytest.approx(0.026, abs=1e-3)
    assert power_ceiling(250, 100, 5, 0.10) == 1.0


def test_power_ceiling_matches_monte_carlo_classical_and_conditional():
    """Verify exact DP against direct Monte Carlo simulation of the reference model."""
    rng = np.random.default_rng(1234)
    n_calib, n_test, n_anom, alpha = 14, 12, 2, 0.25
    m0 = n_test - n_anom
    trials = 8000

    # Classical Empirical()
    exact_cls = power_ceiling(n_calib, n_test, n_anom, alpha)
    hits = 0
    for _ in range(trials):
        cal = rng.uniform(size=n_calib)
        nulls = rng.uniform(size=m0)
        counts = np.sum(cal[:, None] >= nulls[None, :], axis=0)
        p_vals = np.concatenate(
            (np.full(n_anom, 1.0 / (n_calib + 1)), (counts + 1.0) / (n_calib + 1))
        )
        rejected = false_discovery_control(p_vals, method="bh") <= alpha
        if rejected[:n_anom].all():
            hits += 1
    assert exact_cls == pytest.approx(hits / trials, abs=0.02)

    # ConditionalEmpirical(method="simes")
    est = ConditionalEmpirical(method="simes", delta=0.1)
    exact_cond = power_ceiling(n_calib, n_test, n_anom, 0.45, estimation=est)
    grid = conditional_p_grid(n_calib, est, single_floor=False)
    hits_cond = 0
    for _ in range(trials):
        cal = rng.uniform(size=n_calib)
        nulls = rng.uniform(size=m0)
        counts = np.sum(cal[:, None] >= nulls[None, :], axis=0)
        p_vals = np.concatenate((np.full(n_anom, grid[0]), grid[counts]))
        rejected = false_discovery_control(p_vals, method="bh") <= 0.45
        if rejected[:n_anom].all():
            hits_cond += 1
    assert exact_cond == pytest.approx(hits_cond / trials, abs=0.02)


def test_power_ceiling_boundary_cases_and_validation():
    # Floor exceeds alpha -> 0.0
    assert power_ceiling(5, 100, 1, 0.05) == 0.0
    assert power_ceiling(5, 5, 5, 0.05) == 0.0
    # Floor <= alpha * m1 / m -> 1.0
    assert power_ceiling(50, 10, 2, 0.10) == 1.0
    assert power_ceiling(50, 5, 5, 0.10) == 1.0
    # ConditionalEmpirical boundary cases (0.0 and 1.0)
    cond_dkwm = ConditionalEmpirical(method="dkwm", delta=0.1)
    assert power_ceiling(10, 100, 1, 0.05, estimation=cond_dkwm) == 0.0
    assert power_ceiling(5000, 10, 5, 0.5, estimation=cond_dkwm) == 1.0
    # Explicit classical Empirical()
    assert power_ceiling(100, 100, 5, 0.10, estimation=Empirical()) == pytest.approx(
        0.026, abs=1e-3
    )
    # Very large n_calib exercises early break on vanishing remaining mass
    val = power_ceiling(10000, 200, 1, 0.01)
    assert 0.0 <= val <= 1.0

    with pytest.raises(ValueError, match="cannot exceed"):
        power_ceiling(100, 10, 11, 0.05)
    with pytest.raises(ValueError, match="tie_break='classical'"):
        power_ceiling(
            100, 10, 1, 0.05, estimation=ConditionalEmpirical(tie_break="randomized")
        )
    with pytest.raises(ValueError, match="supports classical"):
        power_ceiling(100, 10, 1, 0.05, estimation=Probabilistic())
    with pytest.raises(ValueError, match="p_grid must have length"):
        exact_bh_power_ceiling(10, 10, 1, 0.1, p_grid=np.array([0.1, 0.2]))


def test_min_calibration_size_bh_and_fpr_exactness():
    assert min_calibration_size(n_test=1000, n_anomalies=5, alpha=0.10) == 1999
    assert min_calibration_size(n_test=500, n_anomalies=1, alpha=0.05) == 9999
    assert (
        min_calibration_size(
            n_test=10, n_anomalies=10, alpha=0.5, estimation=Empirical()
        )
        == 1
    )

    # ConditionalEmpirical (simes, dkwm, asymptotic) exact minimality
    for method in ("simes", "dkwm", "asymptotic"):
        est = ConditionalEmpirical(method=method, delta=0.1)
        n_req = min_calibration_size(
            n_test=100, alpha=0.2, n_anomalies=5, estimation=est
        )
        thresh = 0.2 * 5 / 100
        assert conditional_p_grid(n_req, est, single_floor=True)[0] <= thresh
        assert conditional_p_grid(n_req - 1, est, single_floor=True)[0] > thresh

    # Small n linear scan branch (<= 32)
    est_simes = ConditionalEmpirical(method="simes", delta=0.1)
    n_small = min_calibration_size(
        n_test=10, alpha=0.5, n_anomalies=5, estimation=est_simes
    )
    assert 1 <= n_small <= 32

    # FPRCertificate planning: exact minimality
    n_fpr = min_calibration_size(target_fpr=0.10, confidence=0.95)
    assert np.isfinite(
        FPRCertificate.from_scores(
            np.arange(n_fpr, dtype=float), confidence=0.95
        ).threshold_for(0.10)
    )
    assert np.isinf(
        FPRCertificate.from_scores(
            np.arange(n_fpr - 1, dtype=float), confidence=0.95
        ).threshold_for(0.10)
    )
    # Large target_fpr returns 1
    assert min_calibration_size(target_fpr=0.99, confidence=0.5) == 1


def test_min_calibration_size_validation_errors():
    with pytest.raises(ValueError, match="Specify exactly one"):
        min_calibration_size()
    with pytest.raises(ValueError, match="Specify exactly one"):
        min_calibration_size(n_test=100, target_fpr=0.05)
    with pytest.raises(ValueError, match="cannot exceed"):
        min_calibration_size(n_test=10, n_anomalies=11, alpha=0.05)
    with pytest.raises(ValueError, match="tie_break='classical'"):
        min_calibration_size(
            n_test=10,
            alpha=0.05,
            estimation=ConditionalEmpirical(tie_break="randomized"),
        )
    with pytest.raises(ValueError, match="method='mc'"):
        min_calibration_size(
            n_test=10,
            alpha=0.05,
            estimation=ConditionalEmpirical(method="mc"),
        )
    with pytest.raises(ValueError, match="supports classical"):
        min_calibration_size(n_test=10, alpha=0.05, estimation=Probabilistic())
    with pytest.raises(ValueError, match="exceeds supported search bound"):
        min_calibration_size(target_fpr=1e-7, confidence=0.95)
    with pytest.raises(ValueError, match="exceeds supported search bound"):
        min_calibration_size(
            n_test=1000,
            alpha=1e-9,
            n_anomalies=1,
            estimation=ConditionalEmpirical(method="dkwm", delta=0.05),
        )


# ---------------------------------------------------------------------------
# diagnose_setup: standalone and fitted regimes
# ---------------------------------------------------------------------------


def test_diagnose_setup_standalone_modes_and_summaries():
    # Classical Split BH with delta_bh > 1 and feasible rank
    s1 = diagnose_setup(n_calib=1000, n_test=1000, alpha=0.10, n_anomalies=5)
    assert isinstance(s1, SetupDiagnostics)
    assert s1.regime == "split_bh"
    assert s1.p_min == pytest.approx(1.0 / 1001)
    assert s1.k_min == 10
    assert s1.any_rank_feasible is True
    assert s1.delta_bh == pytest.approx(2000.0 / 1001.0)
    assert s1.power_ceiling == pytest.approx(0.031, abs=1e-3)
    assert s1.min_calibration_size == 1999
    assert s1.fpr_floor is not None and 0.0 < s1.fpr_floor < 0.1
    text1 = s1.summary()
    assert "SetupDiagnostics" in text1
    assert "power_ceiling=" in text1
    assert "fpr_bounds" in text1

    # Prevalence conversion and hard impossible floor (p_min > alpha)
    s_imp = diagnose_setup(n_calib=10, n_test=100, alpha=0.05, prevalence=0.05)
    assert s_imp.n_anomalies == 5
    assert s_imp.any_rank_feasible is False
    assert s_imp.power_ceiling == 0.0
    assert any("No rank is feasible" in n for n in s_imp.notes)

    # Storey-BH standalone
    s_storey = diagnose_setup(
        n_calib=200, n_test=100, alpha=0.05, n_anomalies=5, method="storey"
    )
    assert s_storey.regime == "split_storey"
    assert s_storey.power_ceiling is None
    assert any("Storey-BH" in n for n in s_storey.notes)

    # Randomized Empirical and Probabilistic standalone
    s_rand = diagnose_setup(
        n_calib=200,
        n_test=100,
        alpha=0.05,
        estimation=Empirical(tie_break="randomized"),
    )
    assert s_rand.regime == "randomized_bh"
    assert s_rand.p_min is None
    assert "Randomized" in s_rand.summary()

    s_prob = diagnose_setup(
        n_calib=200, n_test=100, alpha=0.05, estimation=Probabilistic()
    )
    assert s_prob.regime == "probabilistic"
    assert s_prob.p_min is None
    assert any("no finite-sample validity guarantee" in n for n in s_prob.notes)

    # ConditionalEmpirical with mc (min_calibration_size omitted) and huge search bound
    mc_est = ConditionalEmpirical(method="mc", mc_num_simulations=100)
    mc_est.set_seed(7)
    s_mc = diagnose_setup(
        n_calib=50,
        n_test=20,
        alpha=0.2,
        n_anomalies=2,
        estimation=mc_est,
    )
    assert s_mc.regime == "conditional_bh"
    assert s_mc.min_calibration_size is None
    assert s_mc.power_ceiling is not None

    s_huge = diagnose_setup(
        n_calib=50,
        n_test=1000,
        alpha=1e-9,
        estimation=ConditionalEmpirical(method="dkwm", delta=0.05),
    )
    assert s_huge.min_calibration_size is None


def test_diagnose_setup_validation_errors():
    det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=50),
        score_polarity="higher_is_anomalous",
        seed=0,
    )
    with pytest.raises(NotFittedError):
        diagnose_setup(det, n_test=10)

    rng = np.random.default_rng(1)
    det.fit(rng.normal(size=(100, 2)))

    with pytest.raises(ValueError, match="Provide either n_test or x_test"):
        diagnose_setup(n_calib=50)
    with pytest.raises(ValueError, match="does not match x_test row count"):
        diagnose_setup(det, n_test=5, x_test=np.zeros((10, 2)))
    with pytest.raises(ValueError, match="Provide either a fitted detector or n_calib"):
        diagnose_setup(n_test=10)
    with pytest.raises(TypeError, match="ConformalDetector"):
        diagnose_setup("not_a_detector", n_test=10)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Pass either detector or n_calib"):
        diagnose_setup(det, n_calib=50, n_test=10)
    with pytest.raises(ValueError, match="Pass either detector or estimation"):
        diagnose_setup(det, n_test=10, estimation=Empirical())
    with pytest.raises(ValueError, match="at most one of n_anomalies or prevalence"):
        diagnose_setup(n_calib=50, n_test=10, n_anomalies=2, prevalence=0.2)
    with pytest.raises(ValueError, match="prevalence must be in"):
        diagnose_setup(n_calib=50, n_test=10, prevalence=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prevalence must be in"):
        diagnose_setup(n_calib=50, n_test=10, prevalence=0.0)
    with pytest.raises(ValueError, match="cannot exceed"):
        diagnose_setup(n_calib=50, n_test=10, n_anomalies=11)


def test_diagnose_setup_fitted_regimes():
    rng = np.random.default_rng(10)
    x_ref = rng.normal(size=(200, 2))
    x_test = rng.normal(size=(20, 2))

    # CrossValidation
    cv_det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=CrossValidation(k=4),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    s_cv = cv_det.diagnose(n_test=20, n_anomalies=2)
    assert s_cv.regime == "resampled_bh"
    assert s_cv.power_ceiling is None
    assert s_cv.fpr_floor is None

    # DerandomizedSplits
    derand_det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=DerandomizedSplits(n_repetitions=3, n_calib=50),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    s_derand = derand_det.diagnose(x_test, n_anomalies=2)
    assert s_derand.regime == "derandomized_ebh"
    assert s_derand.p_min == pytest.approx(1.0 / 51.0)
    assert s_derand.power_ceiling is None

    # Grouped / Mondrian
    groups_ref = np.array(["a"] * 180 + ["b"] * 20)
    grp_det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=100),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref, groups=groups_ref)
    s_grp_all = grp_det.diagnose(n_test=50, alpha=0.05)
    assert s_grp_all.regime == "grouped_bh"
    assert s_grp_all.group_diagnostics is not None
    assert set(s_grp_all.group_diagnostics) == {"a", "b"}
    assert "single-discovery floor-blocked" in s_grp_all.summary()

    s_grp_sub = grp_det.diagnose(x_test[:5], groups=["a"] * 5, alpha=0.5)
    assert s_grp_sub.group_diagnostics is not None
    assert list(s_grp_sub.group_diagnostics) == ["a"]
    assert "all groups single-discovery feasible" in s_grp_sub.summary()

    # Weighted WCS: no x_test, prepared weights, direct x_test, randomized, KDE
    w_det = ConformalDetector(
        detector=_WeightShiftDetector(),
        strategy=Split(n_calib=80),
        weight_estimator=logistic_weight_estimator(),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    s_w_none = w_det.diagnose(n_test=20)
    assert s_w_none.regime == "weighted_wcs"
    assert s_w_none.effective_sample_size is None
    assert any("Pass x_test" in n for n in s_w_none.notes)

    w_det.prepare_weights_for(x_test)
    s_w_prep = w_det.diagnose(n_test=20)
    assert s_w_prep.effective_sample_size is not None
    assert s_w_prep.weighted_p_min_summary is not None
    assert "n_eff=" in s_w_prep.summary()

    s_w_direct = w_det.diagnose(x_test)
    assert s_w_direct.effective_sample_size == pytest.approx(
        s_w_prep.effective_sample_size
    )

    w_rand = ConformalDetector(
        detector=_WeightShiftDetector(),
        strategy=Split(n_calib=80),
        estimation=Empirical(tie_break="randomized"),
        weight_estimator=logistic_weight_estimator(),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    s_wr = w_rand.diagnose(x_test)
    assert s_wr.regime == "randomized_wcs"
    assert s_wr.p_min is None

    w_prob = ConformalDetector(
        detector=_WeightShiftDetector(),
        strategy=Split(n_calib=80),
        estimation=Probabilistic(),
        weight_estimator=logistic_weight_estimator(),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    s_wp = w_prob.diagnose(x_test)
    assert s_wp.regime == "weighted_probabilistic"
    assert any("no finite-sample guarantee" in n for n in s_wp.notes)


# ---------------------------------------------------------------------------
# diagnose_bottleneck and ConformalDetector.diagnose()
# ---------------------------------------------------------------------------


def _make_split_dataset(
    seed: int = 0, n_ref: int = 300, n_in: int = 90, n_an: int = 10, shift: float = 6.0
):
    rng = np.random.default_rng(seed)
    x_ref = rng.normal(size=(n_ref, 2))
    x_in = rng.normal(size=(n_in, 2))
    x_an = rng.normal(loc=[shift, 0.0], size=(n_an, 2))
    x_val = np.vstack([x_in, x_an])
    y_val = np.concatenate([np.zeros(n_in, dtype=int), np.ones(n_an, dtype=int)])
    return x_ref, x_val, y_val


def test_diagnose_bottleneck_all_attributions_and_state_preservation(caplog):
    # 1. "none": strong detector + sufficient calibration
    x_ref, x_val, y_val = _make_split_dataset(
        seed=1, n_ref=600, n_in=90, n_an=10, shift=8.0
    )
    det_ok = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=400),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    # Seed state before diagnose to confirm zero mutation
    det_ok.select(x_val[:10], alpha=0.1)
    prev_result = det_ok._last_result
    prev_sel = det_ok._last_selection_result
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger="nonconform.fdr"):
        rep_ok = det_ok.diagnose(x_val, y_val, alpha=0.1)

    assert isinstance(rep_ok, BottleneckDiagnostics)
    assert rep_ok.bottleneck == "none"
    assert rep_ok.realized_power >= 0.8
    assert det_ok._last_result is prev_result
    assert det_ok._last_selection_result is prev_sel
    df = rep_ok.to_frame()
    assert list(df.columns) == ["procedure", "power", "fdp", "n_selected", "guarantee"]
    assert df.iloc[0]["procedure"] == "current"
    assert "BottleneckDiagnostics" in rep_ok.summary()
    assert caplog.records == []

    # 2. "setup": perfect separation but tiny calibration blocks BH
    det_small_cal = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=20),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nonconform.fdr"):
        rep_setup = det_small_cal.diagnose(x_val, y_val, alpha=0.05)
    assert rep_setup.bottleneck == "setup"
    assert rep_setup.realized_power == 0.0
    assert (
        rep_setup.setup.power_ceiling is not None
        and rep_setup.setup.power_ceiling < 0.5
    )
    assert rep_setup.tail_recall is not None and rep_setup.tail_recall >= 0.9
    assert any("Setup bottleneck" in r for r in rep_setup.recommendations)
    # No spurious select() warnings during diagnose_bottleneck()
    assert caplog.records == []

    # 3. "scoring": ample calibration, high AUROC (>0.85), weak extreme-tail recall
    rng = np.random.default_rng(42)
    x_ref_s = np.column_stack([rng.normal(size=1000), rng.normal(size=1000)])
    # Inliers N(0, 1); anomalies ~1.5 (AUROC ~ 0.92, tail_recall at FPR=0.005 ~ 0)
    x_in_s = np.column_stack([rng.normal(size=95), rng.normal(size=95)])
    x_an_s = np.column_stack(
        [rng.normal(loc=1.5, scale=0.2, size=5), rng.normal(size=5)]
    )
    x_val_s = np.vstack([x_in_s, x_an_s])
    y_val_s = np.concatenate([np.zeros(95, dtype=int), np.ones(5, dtype=int)])
    det_score = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=900),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref_s)
    rep_score = det_score.diagnose(x_val_s, y_val_s, alpha=0.10)
    assert rep_score.bottleneck == "scoring"
    assert rep_score.auroc is not None and rep_score.auroc > 0.85
    assert rep_score.tail_recall is not None and rep_score.tail_recall < 0.5
    assert any("Despite AUROC=" in r for r in rep_score.recommendations)

    # 4. "mixed": both small calibration AND weak scoring
    det_mixed = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=15),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref_s)
    rep_mixed = det_mixed.diagnose(x_val_s, y_val_s, alpha=0.05)
    assert rep_mixed.bottleneck == "mixed"

    # 5. "polarity": inverted detector gives AUROC < 0.35
    det_pol = ConformalDetector(
        detector=_InvertedDetector(),
        strategy=Split(n_calib=400),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    rep_pol = det_pol.diagnose(x_val, y_val, alpha=0.10)
    assert rep_pol.bottleneck == "polarity"
    assert rep_pol.auroc is not None and rep_pol.auroc < 0.35
    assert any("score_polarity" in r for r in rep_pol.recommendations)


def test_diagnose_bottleneck_top_ties_and_calibration_or_procedure():
    """Detect score-ceiling ties (e.g. HBOS-like capping) and procedure cost."""
    rng = np.random.default_rng(7)
    x_ref = rng.normal(size=(500, 2))
    # Cap at 0.5 so many calibration points tie at max=0.5, blocking classical BH
    det_cap = ConformalDetector(
        detector=_ClippedDetector(cap=0.5),
        strategy=Split(n_calib=400),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    x_in = rng.normal(loc=[-2.0, 0.0], size=(40, 2))
    x_an = rng.normal(loc=[3.0, 0.0], size=(10, 2))
    x_val = np.vstack([x_in, x_an])
    y_val = np.concatenate([np.zeros(40, dtype=int), np.ones(10, dtype=int)])

    rep = det_cap.diagnose(x_val, y_val, alpha=0.10)
    assert rep.calib_max_tie_count > 1
    assert rep.fraction_at_calib_max == pytest.approx(1.0)
    assert any("Score-ceiling ties" in r for r in rep.recommendations)
    assert "calib_max_ties=" in rep.summary()

    # calibration_or_procedure: feasible setup + perfect tail recall, but all-anomaly
    # or borderline calibration sample leaves realized_power < target_power.
    x_all_anom = np.full((5, 2), 0.1)
    y_all_anom = np.ones(5, dtype=int)
    det_proc = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=400),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    rep_proc = det_proc.diagnose(x_all_anom, y_all_anom, alpha=0.20)
    assert rep_proc.auroc is None
    assert rep_proc.tail_recall is None
    assert rep_proc.bottleneck == "calibration_or_procedure"
    assert any("calibration-sample variability" in r for r in rep_proc.recommendations)


def test_diagnose_bottleneck_alternatives_across_regimes():
    x_ref, x_val, y_val = _make_split_dataset(
        seed=9, n_ref=500, n_in=45, n_an=5, shift=6.0
    )

    # ConditionalEmpirical (method="bh" and method="storey")
    cond_det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=300),
        estimation=ConditionalEmpirical(method="dkwm", delta=0.1),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    rep_cond_bh = cond_det.diagnose(x_val, y_val, alpha=0.10, method="bh")
    alt_names = [a.name for a in rep_cond_bh.alternatives]
    assert "marginal_bh" in alt_names
    assert "conditional_storey_bh" in alt_names
    assert "fpr_certificate" in alt_names
    assert len(alt_names) == len(set(alt_names))
    if rep_cond_bh.realized_power < 0.5:
        assert any(
            "Conditional-validity cost" in r for r in rep_cond_bh.recommendations
        )

    rep_cond_storey = cond_det.diagnose(x_val, y_val, alpha=0.10, method="storey")
    alt_names_s = [a.name for a in rep_cond_storey.alternatives]
    assert "marginal_bh" in alt_names_s
    assert "conditional_bh" in alt_names_s
    assert len(alt_names_s) == len(set(alt_names_s))

    # Classical Storey-BH -> offers marginal_bh + randomized_bh + fpr_certificate
    std_det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=300),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    rep_storey = std_det.diagnose(x_val, y_val, alpha=0.10, method="storey")
    assert {a.name for a in rep_storey.alternatives} == {
        "marginal_bh",
        "randomized_bh",
        "fpr_certificate",
    }

    # Randomized Empirical -> offers classical_bh + fpr_certificate
    rand_det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=300),
        estimation=Empirical(tie_break="randomized"),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    rep_rand = rand_det.diagnose(x_val, y_val, alpha=0.10)
    assert {a.name for a in rep_rand.alternatives} == {
        "classical_bh",
        "fpr_certificate",
    }

    # Probabilistic -> offers classical_bh + fpr_certificate
    prob_det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=300),
        estimation=Probabilistic(n_trials=3),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    rep_prob = prob_det.diagnose(x_val, y_val, alpha=0.10)
    assert {a.name for a in rep_prob.alternatives} == {
        "classical_bh",
        "fpr_certificate",
    }

    # DerandomizedSplits -> offers single_split_bh
    derand_det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=DerandomizedSplits(n_repetitions=4, n_calib=150),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    rep_derand = derand_det.diagnose(x_val, y_val, alpha=0.10)
    assert [a.name for a in rep_derand.alternatives] == ["single_split_bh"]
    assert rep_derand.setup.regime == "derandomized_ebh"
    assert "setup:" in rep_derand.summary()

    with pytest.raises(ValueError, match="groups= is unavailable"):
        derand_det.diagnose(x_val, y_val, groups=["g"] * len(y_val))

    # Grouped / Mondrian -> offers pooled_bh_reference
    groups_ref = np.array(["a"] * 400 + ["b"] * 100)
    groups_val = np.array(["a"] * 45 + ["b"] * 5)
    grp_det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=300),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref, groups=groups_ref)
    rep_grp = grp_det.diagnose(x_val, y_val, groups=groups_val, alpha=0.10)
    assert [a.name for a in rep_grp.alternatives] == ["pooled_bh_reference"]

    # Weighted WCS (classical and probabilistic KDE)
    w_det = ConformalDetector(
        detector=_WeightShiftDetector(),
        strategy=Split(n_calib=250),
        weight_estimator=logistic_weight_estimator(),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    rep_w = w_det.diagnose(x_val, y_val, alpha=0.10, pruning=Pruning.DETERMINISTIC)
    w_alt_names = {a.name for a in rep_w.alternatives}
    assert w_alt_names == {
        "wcs_homogeneous",
        "wcs_heterogeneous",
        "randomized_wcs_homogeneous",
        "unweighted_bh_reference",
    }
    assert rep_w.setup.effective_sample_size is not None

    w_prob_det = ConformalDetector(
        detector=_WeightShiftDetector(),
        strategy=Split(n_calib=250),
        estimation=Probabilistic(n_trials=3),
        weight_estimator=logistic_weight_estimator(),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    rep_wp = w_prob_det.diagnose(x_val, y_val, alpha=0.10, pruning=Pruning.HOMOGENEOUS)
    assert {a.name for a in rep_wp.alternatives} == {
        "wcs_deterministic",
        "wcs_heterogeneous",
        "unweighted_bh_reference",
    }


def test_diagnose_bottleneck_and_convenience_validation_errors():
    x_ref, x_val, y_val = _make_split_dataset(seed=3, n_ref=120, n_in=15, n_an=5)
    det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=Split(n_calib=50),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)

    with pytest.raises(TypeError, match="ConformalDetector"):
        diagnose_bottleneck("bad", x_val, y_val)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_power must be in"):
        diagnose_bottleneck(det, x_val, y_val, target_power=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="target_power must be in"):
        diagnose_bottleneck(det, x_val, y_val, target_power=0.0)
    with pytest.raises(ValueError, match="1D binary array"):
        diagnose_bottleneck(det, x_val, np.zeros((len(y_val), 1)))
    with pytest.raises(ValueError, match="only binary labels"):
        diagnose_bottleneck(det, x_val, np.full(len(y_val), 2))
    with pytest.raises(ValueError, match="at least one anomaly"):
        diagnose_bottleneck(det, x_val, np.zeros(len(y_val), dtype=int))
    with pytest.raises(ValueError, match="x is required when y is provided"):
        det.diagnose(y=y_val)
    with pytest.raises(ValueError, match="Do not pass n_anomalies or prevalence"):
        det.diagnose(x_val, y_val, n_anomalies=5)
    with pytest.raises(ValueError, match="Do not pass n_anomalies or prevalence"):
        det.diagnose(x_val, y_val, prevalence=0.2)


def test_internal_diagnostic_edge_cases(caplog):
    from nonconform._internal.diagnostics import evaluate_wcs_pruning

    assert bh_min_feasible_rank(0.0, 10, 0.05) == 1
    # Vanishing remaining mass early break in exact DP
    assert 0.0 < power_ceiling(50, 200, 1, 0.9) <= 1.0

    n_eff, summary, k_min, any_feas = weighted_weight_diagnostics(
        np.array([1.0, 1.0]), np.array([]), alpha=0.05
    )
    assert n_eff == pytest.approx(2.0)
    assert summary["median"] == 0.0
    assert k_min == 1
    assert any_feas is False

    # Empty WCS first_selection returns (0.0, 0.0, 0)
    p_alt, fdp_alt, sel_alt = evaluate_wcs_pruning(
        p_values=np.array([0.9, 0.9]),
        test_scores=np.array([0.0, 0.0]),
        calib_scores=np.array([1.0, 2.0, 3.0]),
        test_weights=np.array([1.0, 1.0]),
        calib_weights=np.array([1.0, 1.0, 1.0]),
        y_true=np.array([False, True]),
        alpha=0.05,
        pruning=Pruning.HOMOGENEOUS,
        seed=0,
    )
    assert (p_alt, fdp_alt, sel_alt) == (0.0, 0.0, 0)

    empty_metrics = compute_score_tail_metrics(
        np.array([]), np.array([1.0]), np.array([]), tail_fpr=0.05
    )
    assert empty_metrics["auroc"] is None
    assert empty_metrics["fraction_above_calib_max"] == 0.0

    with caplog.at_level(logging.WARNING, logger="nonconform.fdr"):
        warn_weighted_no_discoveries(
            np.array([1.0]), np.array([]), alpha=0.05, pruning_name="DETERMINISTIC"
        )
        warn_derandomized_no_discoveries(
            0, n_calibration=10, alpha=0.05, alpha_bh=0.005
        )
    assert caplog.records == []


def test_summary_and_pruning_recommendation_branches():
    from nonconform.diagnostics import _attribute_bottleneck

    setup_min = SetupDiagnostics(
        regime="randomized_bh",
        n_calib=50,
        n_test=10,
        alpha=0.05,
        n_anomalies=2,
        p_min=None,
        k_min=None,
        any_rank_feasible=None,
        delta_bh=None,
        power_ceiling=None,
        min_calibration_size=None,
        fpr_floor=None,
    )
    rep_min = BottleneckDiagnostics(
        setup=setup_min,
        bottleneck="calibration_or_procedure",
        target_power=0.5,
        realized_power=0.0,
        realized_fdp=0.0,
        n_selected=0,
        auroc=None,
        tail_recall=None,
        tail_fpr=None,
        fraction_above_calib_max=0.0,
        fraction_at_calib_max=0.0,
        calib_max_tie_count=1,
        alternatives=(),
        recommendations=("Inspect stability.",),
    )
    text = rep_min.summary()
    assert "AUROC=" not in text
    assert "alternatives" not in text

    # WCS pruning cost recommendation when HOMOGENEOUS improves over DETERMINISTIC
    hom_alt = AlternativeOutcome(
        name="wcs_homogeneous",
        power=0.8,
        fdp=0.0,
        n_selected=4,
        guarantee="Same WCS FDR assumptions with homogeneous pruning",
    )
    kind, recs = _attribute_bottleneck(
        setup=setup_min,
        realized_power=0.2,
        target_power=0.5,
        auroc=0.95,
        tail_recall=0.9,
        tail_fpr=0.01,
        fraction_above_calib_max=0.9,
        fraction_at_calib_max=0.0,
        calib_max_tie_count=1,
        alternatives=(hom_alt,),
        is_weighted=True,
        pruning=Pruning.DETERMINISTIC,
    )
    assert kind == "calibration_or_procedure"
    assert any("WCS pruning cost" in r for r in recs)


def test_diagnostics_with_dataframe_and_isolation_forest():
    """Verify DataFrame inputs and real sklearn IsolationForest end-to-end."""
    rng = np.random.default_rng(11)
    cols = ["f1", "f2", "f3"]
    df_ref = pd.DataFrame(rng.normal(size=(400, 3)), columns=cols)
    df_val = pd.DataFrame(
        np.vstack([rng.normal(size=(45, 3)), rng.normal(loc=5.0, size=(5, 3))]),
        columns=cols,
    )
    y_val = pd.Series([0] * 45 + [1] * 5)

    det = ConformalDetector(
        detector=IsolationForest(n_estimators=50, random_state=0),
        strategy=Split(n_calib=200),
        score_polarity="higher_is_normal",
        seed=0,
    ).fit(df_ref)

    setup = det.diagnose(df_val, n_anomalies=5)
    assert setup.n_test == 50
    assert setup.n_calib == 200

    report = det.diagnose(df_val, y_val, alpha=0.10)
    assert report.bottleneck == "none"
    assert report.realized_power >= 0.8
    assert isinstance(report.alternatives[0], AlternativeOutcome)


# ---------------------------------------------------------------------------
# Review fixes: Storey feasibility, randomized conditional floor, resampled
# guarantee labels, weight-estimator isolation
# ---------------------------------------------------------------------------


def test_storey_setup_feasibility_uses_smallest_null_proportion():
    # BH: 1/6 > alpha * k / m for every k <= 100 at alpha=0.05.
    bh = diagnose_setup(n_calib=5, n_test=100, alpha=0.05, method="bh")
    assert bh.any_rank_feasible is False
    # Storey: when every p-value is 1/6, pi0_hat = 0.02 and all points are
    # selected, so the setup must not be reported as infeasible.
    storey = diagnose_setup(n_calib=5, n_test=100, alpha=0.05, method="storey")
    assert storey.any_rank_feasible is True
    p_values = np.full(100, 1 / 6)
    from nonconform._internal.p_value_selection import adjusted_p_values

    selected = adjusted_p_values(p_values, method="storey", n_calibration=5) <= 0.05
    assert int(selected.sum()) >= storey.k_min
    assert any("most favorable null-proportion" in n for n in storey.notes)


def test_randomized_conditional_setup_keeps_adjusted_floor():
    est = ConditionalEmpirical(method="dkwm", delta=0.05, tie_break="randomized")
    setup = diagnose_setup(n_calib=10, n_test=100, alpha=0.05, estimation=est)
    assert setup.regime == "conditional_randomized_bh"
    assert setup.any_rank_feasible is False
    est.set_seed(0)
    p_values = est.compute_p_values(
        np.full(200, 99.0), np.random.default_rng(0).normal(size=10), None
    )
    assert setup.p_min is not None
    assert float(np.min(p_values)) >= setup.p_min - 1e-12
    assert any("h(0)" in n for n in setup.notes)


def test_resampled_alternatives_do_not_claim_finite_sample_guarantees():
    x_ref, x_val, y_val = _make_split_dataset(
        seed=31, n_ref=400, n_in=45, n_an=5, shift=6.0
    )
    det = ConformalDetector(
        detector=_FirstColDetector(),
        strategy=CrossValidation(k=4),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    report = det.diagnose(x_val, y_val, alpha=0.10)
    assert report.alternatives
    for alt in report.alternatives:
        assert alt.guarantee.startswith("Reference only")
        assert "CrossValidation" in alt.guarantee or "NO " in alt.guarantee


def test_weighted_diagnose_does_not_refit_users_weight_estimator():
    import pickle

    rng = np.random.default_rng(5)
    x_ref = rng.normal(size=(600, 3))
    batch_a = rng.normal(size=(80, 3))
    batch_b = rng.normal(loc=0.8, size=(80, 3))
    y_b = np.r_[np.zeros(76, dtype=int), np.ones(4, dtype=int)]
    det = ConformalDetector(
        detector=_WeightShiftDetector(),
        strategy=Split(n_calib=300),
        weight_estimator=logistic_weight_estimator(),
        score_polarity="higher_is_anomalous",
        seed=0,
    ).fit(x_ref)
    det.prepare_weights_for(batch_a)
    estimator = det.weight_estimator
    before = pickle.dumps(estimator)

    det.diagnose(batch_b, y_b, alpha=0.1)
    det.diagnose(x=batch_b, alpha=0.1)

    assert det.weight_estimator is estimator
    assert pickle.dumps(det.weight_estimator) == before


def test_no_ceiling_fallback_does_not_claim_setup_supports_target():
    from nonconform.diagnostics import _attribute_bottleneck

    setup = diagnose_setup(n_calib=300, n_test=200, alpha=0.05, n_anomalies=10)
    weighted_setup = SetupDiagnostics(
        regime="weighted_wcs",
        n_calib=300,
        n_test=200,
        alpha=0.05,
        n_anomalies=10,
        p_min=None,
        k_min=None,
        any_rank_feasible=None,
        delta_bh=None,
        power_ceiling=None,
        min_calibration_size=None,
        fpr_floor=None,
    )
    kind, recs = _attribute_bottleneck(
        setup=weighted_setup,
        realized_power=0.0,
        target_power=0.5,
        auroc=1.0,
        tail_recall=1.0,
        tail_fpr=0.0025,
        fraction_above_calib_max=1.0,
        fraction_at_calib_max=0.0,
        calib_max_tie_count=1,
        alternatives=(),
        is_weighted=True,
        pruning=Pruning.HOMOGENEOUS,
    )
    assert kind == "calibration_or_procedure"
    assert not any("Both the setup ceiling" in r for r in recs)
    assert any("no exact setup power ceiling" in r for r in recs)
    assert any("descriptive" in r for r in recs)
    assert setup.power_ceiling is not None
