"""Unit tests for the first-class precomputed-score ScoreCalibrator workflow."""

from __future__ import annotations

import copy
import logging
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control
from sklearn.exceptions import NotFittedError

from nonconform import Empirical, Probabilistic, ScoreCalibrator
from nonconform.enums import Pruning, ScorePolarity
from nonconform.fdr import (
    FDPCertificate,
    FPRCertificate,
    weighted_false_discovery_control_from_arrays,
)
from nonconform.scoring import (
    ConditionalEmpirical,
    calculate_p_val,
    calculate_weighted_p_val,
)


def test_score_calibrator_construction_properties_and_repr():
    cal = ScoreCalibrator(alpha=0.10, seed=7)
    assert not cal.is_calibrated
    assert cal.alpha == pytest.approx(0.10)
    assert cal.seed == 7
    assert cal.score_polarity is ScorePolarity.HIGHER_IS_ANOMALOUS
    assert isinstance(cal.estimation, Empirical)
    assert cal.calibration_groups is None
    assert cal.last_result is None
    assert "calibrated=False" in repr(cal)
    assert "score_polarity='higher_is_anomalous'" in repr(cal)

    with pytest.raises(NotFittedError):
        _ = cal.n_calibration
    with pytest.raises(NotFittedError):
        _ = cal.calibration_scores

    cal.calibrate([0.1, 0.2, 0.3])
    assert cal.is_calibrated
    assert cal.n_calibration == 3
    assert "n_calibration=3" in repr(cal)
    assert not cal.calibration_scores.flags.writeable

    # Failed re-calibration clears stale state
    with pytest.raises(ValueError, match="at least one score"):
        cal.calibrate([])
    assert not cal.is_calibrated


def test_score_calibrator_validation_errors():
    with pytest.raises(TypeError, match="BaseEstimation"):
        ScoreCalibrator(estimation="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="explicit score_polarity"):
        ScoreCalibrator(score_polarity="auto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="explicit score_polarity"):
        ScoreCalibrator(score_polarity=ScorePolarity.AUTO)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="explicit score_polarity"):
        ScoreCalibrator(score_polarity=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="seed must be a non-negative integer"):
        ScoreCalibrator(seed=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="seed must be a non-negative integer"):
        ScoreCalibrator(seed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        ScoreCalibrator(seed=-1)
    assert ScoreCalibrator(seed=np.int64(3)).seed == 3
    with pytest.raises(ValueError, match="alpha"):
        ScoreCalibrator(alpha=0.0)


def test_classical_p_values_bh_storey_and_polarity():
    rng = np.random.default_rng(42)
    cal_scores = rng.normal(size=1000)
    test_scores = np.r_[rng.normal(size=90), rng.normal(loc=5.0, size=10)]

    cal = ScoreCalibrator.from_scores(cal_scores, alpha=0.10, seed=42)
    p_vals = cal.compute_p_values(test_scores)
    expected_p = calculate_p_val(test_scores, cal_scores)
    np.testing.assert_allclose(p_vals, expected_p)

    # BH matches scipy exactly and reproduces via last_result.adjusted_p_values()
    mask_bh = cal.select(test_scores)
    expected_bh = false_discovery_control(expected_p, method="bh") <= 0.10
    np.testing.assert_array_equal(mask_bh, expected_bh)
    assert mask_bh[90:].all()

    res = cal.last_result
    assert res is not None
    np.testing.assert_array_equal(res.adjusted_p_values(method="bh") <= 0.10, mask_bh)

    # Storey-BH works natively and reproduces via last_result.adjusted_p_values()
    mask_storey = cal.select(test_scores, alpha=0.10, method="storey")
    res_storey = cal.last_result
    assert res_storey is not None
    np.testing.assert_array_equal(
        res_storey.adjusted_p_values(method="storey") <= 0.10, mask_storey
    )

    # Polarity="higher_is_normal" negates both calibration and test scores
    cal_inv = ScoreCalibrator.from_scores(
        -cal_scores, score_polarity="higher_is_normal", alpha=0.10
    )
    np.testing.assert_allclose(cal_inv.calibration_scores, cal_scores)
    np.testing.assert_allclose(cal_inv.normalize_scores(-test_scores), test_scores)
    np.testing.assert_allclose(cal_inv.compute_p_values(-test_scores), expected_p)
    np.testing.assert_array_equal(cal_inv.select(-test_scores), mask_bh)


def test_pandas_series_index_preservation_and_single_score():
    cal_series = pd.Series([0.1, 0.4, 0.7, 1.2], index=["c1", "c2", "c3", "c4"])
    test_series = pd.Series([0.0, 2.5], index=["row_a", "row_b"], name="raw_score")

    cal = ScoreCalibrator.from_scores(
        cal_series, score_polarity="higher_is_normal", alpha=0.5
    )
    norm = cal.normalize_scores(test_series)
    assert isinstance(norm, pd.Series)
    assert list(norm.index) == ["row_a", "row_b"]
    assert norm.name == "raw_score"
    np.testing.assert_allclose(norm.to_numpy(), [-0.0, -2.5])

    p_ser = cal.compute_p_values(test_series)
    assert isinstance(p_ser, pd.Series)
    assert p_ser.name == "p_value"
    assert list(p_ser.index) == ["row_a", "row_b"]

    sel_ser = cal.select(test_series, alpha=0.5)
    assert isinstance(sel_ser, pd.Series)
    assert sel_ser.name == "selected"
    assert list(sel_ser.index) == ["row_a", "row_b"]

    # Single-score convenience
    p_one = cal.compute_p_value(0.0)
    assert p_one == pytest.approx(float(p_ser.iloc[0]))

    for bad_scalar in (True, [1.0], np.nan, np.inf, "not_a_number"):
        with pytest.raises(ValueError, match="finite numeric scalar"):
            cal.compute_p_value(bad_scalar)  # type: ignore[arg-type]


def test_empty_test_batch_handling():
    cal = ScoreCalibrator.from_scores([0.1, 0.2, 0.3], alpha=0.1)
    empty = np.array([], dtype=float)
    assert cal.compute_p_values(empty).shape == (0,)
    assert cal.select(empty, method="bh").shape == (0,)
    assert cal.select(empty, method="storey").shape == (0,)
    assert cal.select(
        empty, calib_weights=np.ones(3), test_weights=np.array([], dtype=float)
    ).shape == (0,)


def test_mondrian_group_conditional_workflow():
    rng = np.random.default_rng(7)
    cal_a = rng.normal(loc=0.0, size=200)
    cal_b = rng.normal(loc=10.0, size=200)
    cal_scores = np.r_[cal_a, cal_b]
    cal_groups = np.array(["a"] * 200 + ["b"] * 200)

    cal = ScoreCalibrator.from_scores(cal_scores, groups=cal_groups, alpha=0.10)
    assert "n_groups=2" in repr(cal)
    assert cal.calibration_groups is not None
    assert cal.calibration_groups.shape == (400,)

    # Group "a" score 5.0 is extreme; group "b" score 5.0 is very normal!
    p_a = cal.compute_p_value(5.0, group="a")
    p_b = cal.compute_p_value(5.0, group="b")
    assert p_a == pytest.approx(1.0 / 201.0)
    assert p_b > 0.9

    mask = cal.select([5.0, 5.0, 15.0], groups=["a", "b", "b"], alpha=0.10)
    np.testing.assert_array_equal(mask, [True, False, True])

    # Scope guards for groups
    with pytest.raises(ValueError, match="pass test group labels"):
        cal.compute_p_values([5.0])
    with pytest.raises(ValueError, match="groups= requires Empirical"):
        ScoreCalibrator(estimation=ConditionalEmpirical()).calibrate(
            cal_scores, groups=cal_groups
        )
    with pytest.raises(ValueError, match="method='storey'"):
        cal.select([5.0], groups=["a"], method="storey")
    with pytest.raises(ValueError, match="group-conditional"):
        cal.fpr_bounds()
    with pytest.raises(ValueError, match="group-conditional"):
        cal.fdp_bounds([5.0])

    ungrouped = ScoreCalibrator.from_scores(cal_scores)
    with pytest.raises(ValueError, match="calibrated with groups"):
        ungrouped.compute_p_values([5.0], groups=["a"])


def test_precomputed_weights_wcs_and_validation():
    rng = np.random.default_rng(13)
    cal_scores = rng.normal(size=200)
    test_scores = np.r_[rng.normal(size=16), rng.normal(loc=5.0, size=4)]
    w_cal = rng.uniform(0.5, 2.0, size=200)
    w_test = rng.uniform(0.5, 2.0, size=20)

    cal = ScoreCalibrator.from_scores(cal_scores, alpha=0.10, seed=13)
    p_w = cal.compute_p_values(test_scores, calib_weights=w_cal, test_weights=w_test)
    expected_p = calculate_weighted_p_val(test_scores, cal_scores, w_test, w_cal)
    np.testing.assert_allclose(p_w, expected_p)

    mask_w = cal.select(
        test_scores,
        alpha=0.10,
        calib_weights=w_cal,
        test_weights=w_test,
        pruning=Pruning.DETERMINISTIC,
    )
    expected_mask = weighted_false_discovery_control_from_arrays(
        p_values=expected_p,
        test_scores=test_scores,
        calib_scores=cal_scores,
        test_weights=w_test,
        calib_weights=w_cal,
        alpha=0.10,
        pruning=Pruning.DETERMINISTIC,
    )
    np.testing.assert_array_equal(mask_w, expected_mask)
    assert mask_w[16:].all()

    # Randomized pruning reproducibility via seed
    m1 = cal.select(
        test_scores,
        calib_weights=w_cal,
        test_weights=w_test,
        pruning=Pruning.HOMOGENEOUS,
        seed=99,
    )
    m2 = cal.select(
        test_scores,
        calib_weights=w_cal,
        test_weights=w_test,
        pruning=Pruning.HOMOGENEOUS,
        seed=99,
    )
    np.testing.assert_array_equal(m1, m2)

    # Validation errors for weights
    with pytest.raises(ValueError, match="Provide both calib_weights and test_weights"):
        cal.compute_p_values(test_scores, calib_weights=w_cal)
    with pytest.raises(ValueError, match="Provide both calib_weights and test_weights"):
        cal.compute_p_values(test_scores, test_weights=w_test)
    with pytest.raises(ValueError, match="calib_weights must have length"):
        cal.compute_p_values(test_scores, calib_weights=w_cal[:-1], test_weights=w_test)
    with pytest.raises(ValueError, match="test_weights must have length"):
        cal.compute_p_values(test_scores, calib_weights=w_cal, test_weights=w_test[:-1])
    with pytest.raises(ValueError, match="positive total weight"):
        cal.compute_p_values(
            test_scores, calib_weights=np.zeros_like(w_cal), test_weights=w_test
        )
    with pytest.raises(ValueError, match="method='storey' is unavailable in weighted"):
        cal.select(
            test_scores, method="storey", calib_weights=w_cal, test_weights=w_test
        )

    cal_grp = ScoreCalibrator.from_scores(cal_scores, groups=["g"] * 200)
    with pytest.raises(ValueError, match="unavailable with group-conditional"):
        cal_grp.compute_p_values(
            test_scores, groups=["g"] * 20, calib_weights=w_cal, test_weights=w_test
        )

    cal_cond = ScoreCalibrator.from_scores(
        cal_scores, estimation=ConditionalEmpirical(method="simes", delta=0.1)
    )
    with pytest.raises(ValueError, match="ConditionalEmpirical does not support"):
        cal_cond.compute_p_values(test_scores, calib_weights=w_cal, test_weights=w_test)


def test_conditional_randomized_and_probabilistic_estimators():
    rng = np.random.default_rng(19)
    cal_scores = rng.normal(size=500)
    test_scores = np.r_[rng.normal(size=18), rng.normal(loc=5.0, size=2)]

    # ConditionalEmpirical
    cond = ScoreCalibrator.from_scores(
        cal_scores, estimation=ConditionalEmpirical(method="simes", delta=0.05)
    )
    p_cond = cond.compute_p_values(test_scores)
    assert p_cond[-2:].max() < 0.05
    with pytest.raises(ValueError, match="empirical conformal p-values only"):
        cond.fdp_bounds(test_scores)

    # Randomized Empirical (reproducible with seed)
    r1 = ScoreCalibrator.from_scores(
        cal_scores, estimation=Empirical(tie_break="randomized"), seed=5
    )
    r2 = ScoreCalibrator.from_scores(
        cal_scores, estimation=Empirical(tie_break="randomized"), seed=5
    )
    np.testing.assert_allclose(
        r1.compute_p_values(test_scores), r2.compute_p_values(test_scores)
    )

    # Probabilistic KDE (with metadata preserved in last_result)
    prob = ScoreCalibrator.from_scores(
        cal_scores, estimation=Probabilistic(n_trials=3), seed=5
    )
    p_prob = prob.compute_p_values(test_scores)
    assert p_prob.shape == (20,)
    assert prob.last_result is not None
    assert "kde" in prob.last_result.metadata


def test_fpr_bounds_fdp_bounds_and_pickle_roundtrip():
    rng = np.random.default_rng(29)
    cal_scores = rng.normal(size=1000)
    test_scores = np.r_[rng.normal(size=180), rng.normal(loc=5.0, size=20)]

    cal = ScoreCalibrator.from_scores(cal_scores, seed=0)

    # fpr_bounds does not mutate last_result
    assert cal.last_result is None
    fpr_cert = cal.fpr_bounds(confidence=0.95)
    assert isinstance(fpr_cert, FPRCertificate)
    assert cal.last_result is None
    assert np.isfinite(fpr_cert.threshold_for(0.05))
    assert fpr_cert.select(test_scores, target_fpr=0.05)[180:].all()

    # fdp_bounds returns FDPCertificate and updates last_result
    fdp_cert = cal.fdp_bounds(test_scores, confidence=0.95)
    assert isinstance(fdp_cert, FDPCertificate)
    assert cal.last_result is not None
    # Also reachable from last_result directly
    assert isinstance(cal.last_result.fpr_bounds(confidence=0.95), FPRCertificate)
    assert isinstance(cal.last_result.fdp_bounds(confidence=0.95), FDPCertificate)

    # Pickle and deepcopy roundtrip preserve behavior
    restored = pickle.loads(pickle.dumps(cal))
    copied = copy.deepcopy(cal)
    np.testing.assert_allclose(
        restored.compute_p_values(test_scores), cal.compute_p_values(test_scores)
    )
    np.testing.assert_allclose(
        copied.compute_p_values(test_scores), cal.compute_p_values(test_scores)
    )


def test_empty_selection_warnings():
    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.getLogger("nonconform.fdr")
    handler = _Capture()
    logger.addHandler(handler)
    try:
        rng = np.random.default_rng(31)
        cal_small = ScoreCalibrator.from_scores(rng.normal(size=49))
        clean = rng.normal(size=200)

        assert not cal_small.select(clean, alpha=0.05).any()
        assert any("cannot fall below" in r.getMessage() for r in records)

        records.clear()
        cal_large = ScoreCalibrator.from_scores(rng.normal(size=500))
        assert not cal_large.select(np.zeros(5), alpha=0.05).any()
        assert any(
            "Calibration size is not the limit" in r.getMessage() for r in records
        )

        records.clear()
        cal_grp = ScoreCalibrator.from_scores(rng.normal(size=49), groups=["g"] * 49)
        assert not cal_grp.select(clean, groups=["g"] * 200, alpha=0.05).any()
        assert any("per test group" in r.getMessage() for r in records)

        # Cover unseeded WCS pruning path as well
        cal_unseeded = ScoreCalibrator.from_scores(rng.normal(size=50))
        mask_w = cal_unseeded.select(
            np.array([0.0, 10.0]),
            alpha=0.10,
            calib_weights=np.ones(50),
            test_weights=np.ones(2),
            pruning=Pruning.HOMOGENEOUS,
        )
        assert mask_w.shape == (2,)
    finally:
        logger.removeHandler(handler)


def test_failed_grouped_calibration_leaves_calibrator_uncalibrated():
    cal = ScoreCalibrator().calibrate([1.0, 2.0, 3.0])
    with pytest.raises(TypeError):
        cal.calibrate([10.0, 20.0], groups=[{}, {}])
    assert not cal.is_calibrated
    assert cal.calibration_groups is None
