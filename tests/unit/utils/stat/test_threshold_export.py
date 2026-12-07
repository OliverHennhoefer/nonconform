"""Unit tests for portable CertifiedThreshold export and JSON roundtrips."""

from __future__ import annotations

import copy
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from nonconform import ConformalDetector, Split
from nonconform.enums import ScorePolarity
from nonconform.fdr import CertifiedThreshold, FPRCertificate


def test_export_threshold_roundtrip_and_selection_equivalence(tmp_path):
    rng = np.random.default_rng(42)
    calib = rng.normal(size=1000)
    test = np.r_[rng.normal(size=100), rng.normal(loc=5.0, size=10)]

    cert = FPRCertificate.from_scores(calib, confidence=0.95)
    exported = cert.export_threshold(
        target_fpr=0.05,
        metadata={"model": "demo_v1", "owner": "ml-ops", "tags": ["prod", "v1"]},
    )

    assert isinstance(exported, CertifiedThreshold)
    assert exported.schema_version == "1.0"
    assert exported.method == "ks"
    assert exported.score_polarity is ScorePolarity.HIGHER_IS_ANOMALOUS
    assert exported.comparison == ">="
    assert exported.target_fpr == pytest.approx(0.05)
    assert exported.certified_fpr_upper_bound <= 0.05
    assert 0.0 <= exported.empirical_fpr <= 1.0
    assert exported.confidence == pytest.approx(0.95)
    assert exported.n_calibration == 1000
    assert exported.critical_value == pytest.approx(cert.critical_value)
    assert exported.metadata == {
        "model": "demo_v1",
        "owner": "ml-ops",
        "tags": ["prod", "v1"],
    }
    assert "score >=" in exported.rule_expression()
    assert "CertifiedThreshold(" in repr(exported)

    # Metadata copy cannot mutate internal artifact
    m = exported.metadata
    m["model"] = "tampered"
    assert exported.metadata["model"] == "demo_v1"

    # Exact equivalence with FPRCertificate.select()
    expected_mask = cert.select(test, target_fpr=0.05)
    np.testing.assert_array_equal(exported.select(test), expected_mask)
    for score, flag in zip(test, expected_mask, strict=True):
        assert exported.is_anomalous(float(score)) is bool(flag)

    # pandas Series preserves index
    test_series = pd.Series(test, index=[f"id_{i}" for i in range(test.size)])
    sel_series = exported.select(test_series)
    assert isinstance(sel_series, pd.Series)
    assert sel_series.name == "selected"
    assert list(sel_series.index) == list(test_series.index)
    np.testing.assert_array_equal(sel_series.to_numpy(), expected_mask)

    # Strict RFC 8259 JSON roundtrip & file save/load
    raw_json = exported.to_json()
    parsed = json.loads(raw_json)
    assert parsed["threshold_kind"] == "finite"
    assert isinstance(parsed["threshold_hex"], str)
    assert CertifiedThreshold.from_json(raw_json) == exported

    out_path = exported.save(tmp_path / "threshold.json")
    loaded = CertifiedThreshold.load(out_path)
    assert loaded == exported
    assert loaded.threshold == exported.threshold
    np.testing.assert_array_equal(loaded.select(test), expected_mask)

    # Pickle & deepcopy roundtrip
    assert pickle.loads(pickle.dumps(exported)) == exported
    assert copy.deepcopy(exported) == exported
    assert (exported == "other") is False


def test_export_threshold_preserves_float16_float32_tie_exclusion_through_json():
    """Bit-exact float64 hex roundtrip keeps float16/float32 tied scores excluded."""
    raw_f32 = np.linspace(0.0, 1.0, 1000, dtype=np.float32)
    cert = FPRCertificate.from_scores(raw_f32, confidence=0.95)

    exported = cert.export_threshold(target_fpr=0.05)
    reloaded = CertifiedThreshold.from_json(exported.to_json())

    # Exact float64 bit-for-bit equality
    assert reloaded.threshold.hex() == exported.threshold.hex()
    assert reloaded.threshold == cert.threshold_for(0.05)

    # Test with float16, float32, and float64 tied scores at calibration boundary
    for dtype in (np.float16, np.float32, np.float64):
        probe = raw_f32.astype(dtype)
        np.testing.assert_array_equal(
            reloaded.select(probe), cert.select(probe, target_fpr=0.05)
        )


def test_export_threshold_higher_is_normal_matches_raw_sklearn_detector():
    """Exporting with detector.score_polarity allows raw IsolationForest scoring."""
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(1500, 3))
    x_cal = rng.normal(size=(1000, 3))
    x_test = np.vstack([rng.normal(size=(50, 3)), rng.normal(loc=5.0, size=(10, 3))])

    raw_model = IsolationForest(n_estimators=50, random_state=7).fit(x_train)
    det = ConformalDetector(
        detector=raw_model,
        strategy=Split(),
        seed=7,
    ).calibrate(x_cal)
    assert det.score_polarity is ScorePolarity.HIGHER_IS_NORMAL

    cert = det.fpr_bounds(confidence=0.95)
    raw_scores = raw_model.decision_function(x_test)
    norm_scores = det.score_samples(x_test)
    np.testing.assert_allclose(norm_scores, -raw_scores)

    exported_raw = cert.export_threshold(
        target_fpr=0.05,
        score_polarity=det.score_polarity,
    )
    assert exported_raw.score_polarity is ScorePolarity.HIGHER_IS_NORMAL
    assert exported_raw.comparison == "<="
    assert exported_raw.rule_expression("iforest_score").startswith("iforest_score <=")

    reloaded = CertifiedThreshold.from_json(exported_raw.to_json())
    expected = cert.select(norm_scores, target_fpr=0.05)
    np.testing.assert_array_equal(reloaded.select(raw_scores), expected)
    for raw_s, flag in zip(raw_scores, expected, strict=True):
        assert reloaded.is_anomalous(float(raw_s)) is bool(flag)

    # Also verify float32 tie exclusion in higher_is_normal polarity
    raw_f32 = raw_scores.astype(np.float32)
    np.testing.assert_array_equal(
        reloaded.select(raw_f32), cert.select(-raw_f32, target_fpr=0.05)
    )


def test_export_threshold_infinite_boundaries_strict_rfc8259_json():
    """+inf (empty rule) and -inf (all-flag rule) serialize as strict RFC 8259 JSON."""
    calib = np.linspace(0.0, 1.0, 100)
    cert = FPRCertificate.from_scores(calib, confidence=0.95)

    # Below KS band floor -> +inf (higher_is_anomalous) or -inf (higher_is_normal)
    empty_anom = cert.export_threshold(target_fpr=0.01)
    assert np.isposinf(empty_anom.threshold)
    assert empty_anom.certified_fpr_upper_bound == 0.0
    assert empty_anom.rule_expression() == "FALSE"
    j_empty = empty_anom.to_json()
    d_empty = json.loads(j_empty)
    assert d_empty["threshold"] is None
    assert d_empty["threshold_hex"] is None
    assert d_empty["threshold_kind"] == "pos_inf"
    reloaded_empty = CertifiedThreshold.from_json(j_empty)
    assert reloaded_empty == empty_anom
    assert not reloaded_empty.select(np.array([-1e9, 0.0, 1e9])).any()

    empty_norm = cert.export_threshold(
        target_fpr=0.01, score_polarity="higher_is_normal"
    )
    assert np.isneginf(empty_norm.threshold)
    assert empty_norm.rule_expression() == "FALSE"
    assert json.loads(empty_norm.to_json())["threshold_kind"] == "neg_inf"
    assert CertifiedThreshold.from_json(empty_norm.to_json()) == empty_norm
    assert not empty_norm.select(np.array([-1e9, 0.0, 1e9])).any()

    # Explicit -inf threshold -> universal all-flag rule
    all_anom = cert.export_threshold(threshold=-np.inf)
    assert all_anom.target_fpr is None
    assert np.isneginf(all_anom.threshold)
    assert all_anom.rule_expression() == "TRUE"
    assert all_anom.select(np.array([-1e9, 0.0, 1e9])).all()
    assert CertifiedThreshold.from_json(all_anom.to_json()) == all_anom

    all_norm = cert.export_threshold(
        threshold=-np.inf, score_polarity="higher_is_normal"
    )
    assert np.isposinf(all_norm.threshold)
    assert all_norm.rule_expression() == "TRUE"
    assert all_norm.select(np.array([-1e9, 0.0, 1e9])).all()
    assert CertifiedThreshold.from_json(all_norm.to_json()) == all_norm


def test_certified_threshold_immutability_and_validation_errors():
    calib = np.linspace(0.0, 1.0, 200)
    cert = FPRCertificate.from_scores(calib, confidence=0.95)
    exp = cert.export_threshold(target_fpr=0.20)
    base = exp.to_dict()

    with pytest.raises(TypeError, match="export_threshold"):
        CertifiedThreshold()
    with pytest.raises(AttributeError, match="immutable"):
        exp.threshold = 0.0  # type: ignore[misc]
    with pytest.raises(AttributeError, match="immutable"):
        del exp.threshold  # type: ignore[misc]

    # export_threshold argument guards
    with pytest.raises(ValueError, match="Supply exactly one"):
        cert.export_threshold()
    with pytest.raises(ValueError, match="Supply exactly one"):
        cert.export_threshold(target_fpr=0.2, threshold=0.5)
    with pytest.raises(ValueError, match="threshold must be a scalar"):
        cert.export_threshold(threshold=np.array([0.5, 0.6]))
    with pytest.raises(ValueError, match="score_polarity must be"):
        cert.export_threshold(target_fpr=0.2, score_polarity="auto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="score_polarity must be"):
        cert.export_threshold(target_fpr=0.2, score_polarity=ScorePolarity.AUTO)
    with pytest.raises(TypeError, match="metadata must be a mapping"):
        cert.export_threshold(target_fpr=0.2, metadata=["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="metadata keys must be strings"):
        cert.export_threshold(target_fpr=0.2, metadata={1: "a"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="strictly JSON-serializable"):
        cert.export_threshold(target_fpr=0.2, metadata={"bad": float("nan")})
    with pytest.raises(TypeError, match="at every nesting level"):
        cert.export_threshold(
            target_fpr=0.2,
            metadata={"versions": {1: "first", "1": "second"}},  # type: ignore[dict-item]
        )
    with pytest.raises(TypeError, match="at every nesting level"):
        cert.export_threshold(target_fpr=0.2, metadata={"runs": [{2: "x"}]})  # type: ignore[dict-item]

    # is_anomalous scalar validation
    for bad_score in (True, [1.0], np.nan, np.inf, "bad"):
        with pytest.raises(ValueError, match="finite numeric scalar"):
            exp.is_anomalous(bad_score)  # type: ignore[arg-type]

    # from_json / from_dict validation
    with pytest.raises(ValueError, match="Invalid CertifiedThreshold JSON"):
        CertifiedThreshold.from_json("{not json")
    with pytest.raises(ValueError, match="must be a JSON object"):
        CertifiedThreshold.from_json("[1, 2, 3]")
    with pytest.raises(TypeError, match="payload must be a mapping"):
        CertifiedThreshold.from_dict(["not", "mapping"])  # type: ignore[arg-type]

    missing = dict(base)
    missing.pop("confidence")
    with pytest.raises(ValueError, match="missing required keys"):
        CertifiedThreshold.from_dict(missing)

    with pytest.raises(ValueError, match="Unsupported CertifiedThreshold schema"):
        CertifiedThreshold.from_dict({**base, "schema_version": "2.0"})
    with pytest.raises(ValueError, match="method must be a non-empty string"):
        CertifiedThreshold.from_dict({**base, "method": " "})
    with pytest.raises(ValueError, match="inconsistent with score_polarity"):
        CertifiedThreshold.from_dict({**base, "comparison": "<="})
    with pytest.raises(ValueError, match="threshold_kind must be"):
        CertifiedThreshold.from_dict({**base, "threshold_kind": "nan"})
    with pytest.raises(ValueError, match="pos_inf threshold must have null"):
        CertifiedThreshold.from_dict(
            {
                **base,
                "threshold_kind": "pos_inf",
                "threshold": 1.0,
                "threshold_hex": None,
            }
        )
    with pytest.raises(ValueError, match="neg_inf threshold must have null"):
        CertifiedThreshold.from_dict(
            {
                **base,
                "threshold_kind": "neg_inf",
                "threshold": None,
                "threshold_hex": "0x1p+0",
            }
        )
    with pytest.raises(ValueError, match="threshold_hex must be a string"):
        CertifiedThreshold.from_dict({**base, "threshold_hex": 123})
    with pytest.raises(ValueError, match="Invalid threshold_hex"):
        CertifiedThreshold.from_dict({**base, "threshold_hex": "not-hex"})
    with pytest.raises(ValueError, match="must decode to a finite float"):
        CertifiedThreshold.from_dict({**base, "threshold_hex": "inf"})
    with pytest.raises(ValueError, match="threshold and threshold_hex disagree"):
        CertifiedThreshold.from_dict({**base, "threshold": float(exp.threshold) + 1.0})
    one_ulp = float(np.nextafter(exp.threshold, np.inf))
    with pytest.raises(ValueError, match="threshold and threshold_hex disagree"):
        CertifiedThreshold.from_dict({**base, "threshold": one_ulp})
    with pytest.raises(ValueError, match="requires at least one"):
        CertifiedThreshold.from_dict({**base, "threshold": None, "threshold_hex": None})

    # Hand-edited JSON with only threshold or only threshold_hex still decodes cleanly
    num_only = CertifiedThreshold.from_dict({**base, "threshold_hex": None})
    assert num_only == exp
    hex_only = CertifiedThreshold.from_dict({**base, "threshold": None})
    assert hex_only == exp

    # Unit interval validation
    for bad_unit in (True, "bad", -0.1, 1.5):
        with pytest.raises(ValueError, match="finite float in"):
            CertifiedThreshold.from_dict({**base, "empirical_fpr": bad_unit})
