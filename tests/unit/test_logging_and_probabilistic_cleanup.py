"""Tests for WCS logger hygiene, Probabilistic caching, and JackknifeBootstrap.mode."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from nonconform import JackknifeBootstrap, Probabilistic
from nonconform.enums import ConformalMode
from nonconform.fdr import weighted_false_discovery_control_from_arrays


def test_jackknife_bootstrap_exposes_mode_property():
    assert JackknifeBootstrap().mode == "plus"
    assert JackknifeBootstrap(mode="single_model").mode == "single_model"
    assert JackknifeBootstrap(mode=ConformalMode.SINGLE_MODEL).mode == "single_model"


def test_wcs_does_not_mutate_root_nonconform_logger_handlers():
    root = logging.getLogger("nonconform")
    original_handlers = list(root.handlers)
    original_propagate = root.propagate
    root.handlers.clear()
    root.propagate = True
    try:
        weighted_false_discovery_control_from_arrays(
            p_values=np.array([0.05, 0.5]),
            test_scores=np.array([2.0, 0.1]),
            calib_scores=np.array([0.1, 0.2, 0.3, 0.4]),
            test_weights=np.array([1.0, 1.0]),
            calib_weights=np.array([1.0, 1.0, 1.0, 1.0]),
            alpha=0.1,
        )
        assert root.handlers == []
        assert root.propagate is True
    finally:
        root.handlers[:] = original_handlers
        root.propagate = original_propagate


def test_probabilistic_accepts_list_inputs_and_caches_cdf_grid(
    monkeypatch: pytest.MonkeyPatch,
):
    pytest.importorskip("KDEpy", reason="KDEpy not installed")
    rng = np.random.default_rng(0)
    calib = rng.normal(size=60).tolist()
    est = Probabilistic(n_trials=0)
    est.set_seed(0)

    first = est.compute_p_values([0.0, 2.0], calib)
    assert first.shape == (2,)
    assert np.all((first >= 0.0) & (first <= 1.0))

    # Second call with identical calibration data should reuse cached CDF grid
    # without calling KDE.evaluate again.
    from unittest.mock import MagicMock

    spy = MagicMock(wraps=est._kde_model.evaluate)
    monkeypatch.setattr(est._kde_model, "evaluate", spy)
    second = est.compute_p_values([0.0, 2.0], calib)
    spy.assert_not_called()
    np.testing.assert_allclose(first, second)


def test_probabilistic_rejects_non_positive_kde_normalizer(
    monkeypatch: pytest.MonkeyPatch,
):
    kdepy = pytest.importorskip("KDEpy", reason="KDEpy not installed")

    def _zero_pdf(self: object, n_points: int) -> tuple[np.ndarray, np.ndarray]:
        return np.linspace(0.0, 1.0, n_points), np.zeros(n_points, dtype=float)

    monkeypatch.setattr(kdepy.FFTKDE, "evaluate", _zero_pdf)
    est = Probabilistic(n_trials=0)
    est.set_seed(0)
    with pytest.raises(ValueError, match="normalization constant"):
        est.compute_p_values([0.5], np.linspace(0.0, 1.0, 30))
