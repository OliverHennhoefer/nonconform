"""Regression tests for edge-case fixes and input validation."""

from __future__ import annotations

import pickle
import warnings
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nonconform import (
    ConformalDetector,
    CrossValidation,
    Split,
    logistic_weight_estimator,
)
from nonconform._internal.conditional_calibration import (
    calibrate_conditional_p_values,
    compute_aseq,
    estimate_fs_correction,
    validate_delta,
)
from nonconform.fdr import (
    FDPCertificate,
    weighted_false_discovery_control_from_arrays,
)
from nonconform.martingales import (
    AlarmConfig,
    PowerMartingale,
    SimpleJumperMartingale,
    SimpleMixtureMartingale,
)
from nonconform.metrics import false_discovery_rate, statistical_power
from nonconform.monitoring import ExchangeabilityMonitor, SequentialRankConformalizer
from nonconform.weighting import (
    BaseWeightEstimator,
    BootstrapBaggedWeightEstimator,
)


@pytest.mark.parametrize("boost", [True, False])
def test_fdp_certificate_pickle_and_deepcopy(boost: bool):
    p_values = np.array([0.01, 0.05, 0.2, 0.8])
    cert = FDPCertificate.from_p_values(
        p_values, n_calibration=100, method="ks", boost=boost
    )

    for copy_cert in (pickle.loads(pickle.dumps(cert)), deepcopy(cert)):
        assert copy_cert.method == cert.method
        assert copy_cert.boost == cert.boost
        assert copy_cert.n_calibration == cert.n_calibration
        np.testing.assert_array_equal(copy_cert.p_values, cert.p_values)
        np.testing.assert_array_equal(copy_cert.fdp_upper_bounds, cert.fdp_upper_bounds)
        assert copy_cert.bound_at(0.0) == 0.0
        assert copy_cert.bound_at(0.05) == cert.bound_at(0.05)


def test_cross_validation_does_not_mutate_nested_detector_or_alias_list():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 2))
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("det", IsolationForest(n_estimators=10, random_state=0)),
        ]
    )
    cv = CrossValidation(k=2, mode="plus")
    models_first, _ = cv.fit_calibrate(x, pipe, seed=0)
    assert not hasattr(pipe.named_steps["scaler"], "mean_")
    first_snapshot = list(models_first)

    models_second, _ = cv.fit_calibrate(x, pipe, seed=1)
    assert models_first == first_snapshot
    assert models_first is not models_second


def test_exchangeability_monitor_rejects_grouped_split_detector():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 2))
    groups = np.array(["a"] * 30 + ["b"] * 30)
    detector = ConformalDetector(
        detector=IsolationForest(n_estimators=10, random_state=1),
        strategy=Split(n_calib=0.5),
        seed=1,
    ).fit(x, groups=groups)

    with pytest.raises(ValueError, match="group-conditional"):
        ExchangeabilityMonitor.from_split_detector(
            detector, martingale=SimpleJumperMartingale()
        )


def test_sequential_conformalizer_numpy_seed_and_update_many_equivalence():
    conformalizer = SequentialRankConformalizer(seed=np.int64(7))
    assert conformalizer.seed == 7
    assert type(conformalizer.seed) is int
    conformalizer.prime_many([1.0, 2.0])
    scores = conformalizer.scores
    scores[0] = -999.0
    assert conformalizer.scores[0] == 1.0

    rng = np.random.default_rng(2)
    x_fit = rng.normal(size=(40, 2))
    x_stream = rng.normal(size=(6, 2))
    m1 = ExchangeabilityMonitor(
        IsolationForest(n_estimators=10, random_state=2),
        martingale=SimpleJumperMartingale(),
        seed=2,
    ).fit(x_fit)
    m2 = ExchangeabilityMonitor(
        IsolationForest(n_estimators=10, random_state=2),
        martingale=SimpleJumperMartingale(),
        seed=2,
    ).fit(x_fit)
    s1 = [m1.update(row) for row in x_stream]
    s2 = m2.update_many(x_stream)
    assert s1 == s2


def test_simple_jumper_jump_one_emits_no_warning_and_martingale_validation():
    jumper = SimpleJumperMartingale(jump=1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state = jumper.update(0.25)
    assert not caught
    assert np.isfinite(state.log_martingale)

    with pytest.raises(TypeError, match="AlarmConfig"):
        PowerMartingale(alarm_config="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="numeric scalar"):
        PowerMartingale().update_many(["not-a-number"])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="ville_threshold"):
        AlarmConfig(ville_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="epsilon"):
        PowerMartingale(epsilon=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="jump"):
        SimpleJumperMartingale(jump=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_grid"):
        SimpleMixtureMartingale(n_grid=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_epsilon"):
        SimpleMixtureMartingale(min_epsilon=True)  # type: ignore[arg-type]


def test_simple_mixture_keeps_accepting_integral_float_n_grid():
    assert SimpleMixtureMartingale(n_grid=5.0).epsilons.size == 5  # type: ignore[arg-type]
    assert SimpleMixtureMartingale(n_grid=np.int64(5)).epsilons.size == 5
    with pytest.raises(ValueError, match="n_grid"):
        SimpleMixtureMartingale(n_grid=5.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_grid"):
        SimpleMixtureMartingale(n_grid=float("nan"))  # type: ignore[arg-type]


class _ZeroWeightEstimator(BaseWeightEstimator):
    def __init__(self) -> None:
        self._is_fitted = False

    def fit(self, calibration_samples: np.ndarray, test_samples: np.ndarray) -> None:
        self._w_calib = np.zeros(len(calibration_samples), dtype=float)
        self._w_test = np.zeros(len(test_samples), dtype=float)
        self._is_fitted = True

    def _get_stored_weights(self) -> tuple[np.ndarray, np.ndarray]:
        return self._w_calib.copy(), self._w_test.copy()

    def _score_new_data(
        self, calibration_samples: np.ndarray, test_samples: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.zeros(len(calibration_samples), dtype=float),
            np.zeros(len(test_samples), dtype=float),
        )


def test_weight_estimators_reject_empty_test_and_handle_zero_weights():
    rng = np.random.default_rng(3)
    calib = rng.normal(size=(20, 2))
    empty = np.empty((0, 2))

    with pytest.raises(ValueError, match="Test samples are empty"):
        logistic_weight_estimator().fit(calib, empty)

    bagged = BootstrapBaggedWeightEstimator(logistic_weight_estimator(), n_bootstraps=2)
    with pytest.raises(ValueError, match="Test samples are empty"):
        bagged.fit(calib, empty)

    zero_est = _ZeroWeightEstimator()
    zero_est.fit(calib, rng.normal(size=(10, 2)))
    assert zero_est.get_weights()[0].shape == (20,)

    zero_bagged = BootstrapBaggedWeightEstimator(
        _ZeroWeightEstimator(), n_bootstraps=2, clip_quantile=None
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        zero_bagged.fit(calib, rng.normal(size=(10, 2)))
    assert not caught
    w_c, w_t = zero_bagged.get_weights()
    np.testing.assert_array_equal(w_c, np.zeros(20))
    np.testing.assert_array_equal(w_t, np.zeros(10))


def test_metrics_accept_lists_return_python_float_and_check_shapes():
    fdr = false_discovery_rate([1, 0, 1, 0], [1, 1, 0, 0])
    power = statistical_power([1, 0, 1, 0], [1, 1, 0, 0])
    assert fdr == 0.5 and type(fdr) is float
    assert power == 0.5 and type(power) is float

    with pytest.raises(ValueError, match="same shape"):
        false_discovery_rate(np.array([1, 0]), np.array([[1], [0]]))
    with pytest.raises(ValueError, match="same shape"):
        statistical_power(np.array([1, 0]), np.array([[1], [0]]))


def test_prepare_weights_for_checks_feature_names_and_clears_stale_weights():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(60, 2))
    x_test = rng.normal(size=(10, 2))
    df_fit = pd.DataFrame(x, columns=["a", "b"])
    df_good = pd.DataFrame(x_test, columns=["a", "b"])
    df_bad = pd.DataFrame(x_test, columns=["a", "c"])
    weighted = ConformalDetector(
        detector=IsolationForest(n_estimators=10, random_state=4),
        strategy=Split(n_calib=0.5),
        weight_estimator=logistic_weight_estimator(),
        seed=4,
    ).fit(df_fit)
    weighted.prepare_weights_for(df_good)
    with pytest.raises(ValueError, match="feature names"):
        weighted.prepare_weights_for(df_bad)
    with pytest.raises(RuntimeError, match="Weights are not prepared"):
        weighted.compute_p_values(df_good, refit_weights=False)


def test_simple_jumper_respects_jump_attribute_mutation():
    mutated = SimpleJumperMartingale(jump=0.01)
    mutated.jump = 1.0
    fresh = SimpleJumperMartingale(jump=1.0)
    for p in (0.2, 0.2, 0.2):
        assert mutated.update(p).log_martingale == pytest.approx(
            fresh.update(p).log_martingale
        )


def test_bool_and_seed_validation_guards():
    from nonconform._internal.validation import (
        validate_positive_finite,
        validate_probability,
    )

    with pytest.raises(ValueError, match="numeric value"):
        validate_probability("alpha", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\), got 1\.5"):
        validate_probability("alpha", 1.5)
    with pytest.raises(ValueError, match="positive finite"):
        validate_positive_finite("threshold", True)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="n_calib"):
        Split(n_calib=True).fit_calibrate(  # type: ignore[arg-type]
            np.zeros((10, 2)), IsolationForest(n_estimators=5, random_state=0)
        )

    with pytest.raises(ValueError, match="seed"):
        weighted_false_discovery_control_from_arrays(
            p_values=np.array([0.05]),
            test_scores=np.array([1.0]),
            calib_scores=np.array([0.1, 0.2]),
            test_weights=np.array([1.0]),
            calib_weights=np.array([1.0, 1.0]),
            seed=-1,
        )

    with pytest.raises(ValueError, match="delta"):
        validate_delta(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="k"):
        compute_aseq(20, True, 0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_mc"):
        estimate_fs_correction(0.1, 20, n_mc=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="simes_kden"):
        calibrate_conditional_p_values(
            np.array([0.1]),
            n_calibration=20,
            delta=0.1,
            method="simes",
            simes_kden=True,  # type: ignore[arg-type]
        )
