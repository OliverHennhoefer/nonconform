"""Private mathematics and validation for raw-score FPR certificates."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.stats import ksone

from nonconform.structures import ConformalResult

from .certificates import validate_scope
from .constants import ScorePolarity
from .provenance import parse_result_provenance
from .validation import (
    as_1d_numeric,
    validate_finite,
    validate_positive_integer,
    validate_probability,
)

THRESHOLD_SCHEMA_VERSION = "1.0"
ThresholdKind = Literal["finite", "pos_inf", "neg_inf"]


def as_calibration_scores(name: str, values: np.ndarray) -> np.ndarray:
    """Normalize a nonempty, finite one-dimensional score array."""
    scores = as_scores(name, values)
    if scores.size == 0:
        raise ValueError(f"{name} must contain at least one score.")
    return scores


def as_scores(name: str, values: np.ndarray) -> np.ndarray:
    """Normalize a possibly empty, finite one-dimensional score array."""
    scores = as_1d_numeric(name, values).astype(float, copy=True)
    validate_finite(name, scores)
    return scores


def as_finite_scalar(name: str, value: Any) -> np.float64:
    """Validate a finite numeric scalar and return it as numpy.float64."""
    if isinstance(value, bool | np.bool_) or np.ndim(value) != 0:
        raise ValueError(f"{name} must be a finite numeric scalar.")
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric scalar.") from exc
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite numeric scalar.")
    return np.float64(scalar)


def as_threshold_query(
    threshold: float | np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Normalize scalar or vector score thresholds, allowing infinities."""
    try:
        values = np.asarray(threshold, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be a numeric scalar or 1D array.") from exc
    scalar_input = values.ndim == 0
    values = np.atleast_1d(values)
    if values.ndim != 1:
        raise ValueError(
            f"threshold must be a scalar or 1D array, got shape {values.shape!r}."
        )
    if np.any(np.isnan(values)):
        raise ValueError("threshold must not contain NaN values.")
    return values.astype(float, copy=True), scalar_input


def validate_target_fpr(target_fpr: float) -> float:
    """Validate an operational target false-positive rate."""
    return validate_probability("target_fpr", target_fpr)


def validate_unit_interval(name: str, value: Any) -> float:
    """Validate a finite numeric scalar in [0, 1]."""
    if isinstance(value, bool | np.bool_):
        raise ValueError(f"{name} must be a finite float in [0, 1].")
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float in [0, 1].") from exc
    if not math.isfinite(scalar) or not (0.0 <= scalar <= 1.0):
        raise ValueError(f"{name} must be a finite float in [0, 1], got {value!r}.")
    return scalar


_POLARITY_TO_STR: dict[ScorePolarity, str] = {
    ScorePolarity.HIGHER_IS_ANOMALOUS: "higher_is_anomalous",
    ScorePolarity.HIGHER_IS_NORMAL: "higher_is_normal",
}
_STR_TO_POLARITY: dict[str, ScorePolarity] = {
    name: member for member, name in _POLARITY_TO_STR.items()
}


def polarity_to_str(polarity: ScorePolarity) -> str:
    """Serialize an explicit ScorePolarity enum to its canonical string literal."""
    return _POLARITY_TO_STR[polarity]


def normalize_export_polarity(polarity: Any) -> ScorePolarity:
    """Validate explicit score polarity for portable threshold export."""
    if isinstance(polarity, ScorePolarity):
        if polarity in _POLARITY_TO_STR:
            return polarity
    elif isinstance(polarity, str):
        resolved = _STR_TO_POLARITY.get(polarity.strip().lower())
        if resolved is not None:
            return resolved
    raise ValueError(
        "score_polarity must be 'higher_is_anomalous', 'higher_is_normal', "
        f"or ScorePolarity; got {polarity!r}."
    )


def _require_string_keys(value: Any) -> None:
    """Reject nested mappings with non-string keys, which JSON would coerce."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, Mapping):
            for key, val in item.items():
                if not isinstance(key, str):
                    raise TypeError(
                        "metadata keys must be strings at every nesting level, "
                        f"got {type(key).__name__}."
                    )
                stack.append(val)
        elif isinstance(item, list | tuple):
            stack.extend(item)


def validate_json_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Copy and validate optional user metadata as strict RFC 8259 JSON."""
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping with string keys or None.")
    copied: dict[str, Any] = {}
    for key, val in metadata.items():
        if not isinstance(key, str):
            raise TypeError(f"metadata keys must be strings, got {type(key).__name__}.")
        _require_string_keys(val)
        copied[key] = deepcopy(val)
    try:
        json.dumps(copied, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "metadata must be strictly JSON-serializable (no NaN, Infinity, "
            "or unsupported objects)."
        ) from exc
    return copied


def encode_threshold_value(
    value: float | np.floating[Any],
) -> tuple[float | None, str | None, ThresholdKind]:
    """Encode a float64 threshold (including +-inf) for strict RFC 8259 JSON."""
    val = float(value)
    if math.isinf(val):
        return None, None, "pos_inf" if val > 0.0 else "neg_inf"
    return val, val.hex(), "finite"


def decode_threshold_value(
    *,
    threshold: Any,
    threshold_hex: Any,
    threshold_kind: Any,
) -> np.float64:
    """Decode and cross-check a portable JSON threshold back into numpy.float64."""
    if threshold_kind == "pos_inf":
        if threshold is not None or threshold_hex is not None:
            raise ValueError(
                "pos_inf threshold must have null threshold and threshold_hex."
            )
        return np.float64(np.inf)
    if threshold_kind == "neg_inf":
        if threshold is not None or threshold_hex is not None:
            raise ValueError(
                "neg_inf threshold must have null threshold and threshold_hex."
            )
        return np.float64(-np.inf)
    if threshold_kind != "finite":
        raise ValueError(
            "threshold_kind must be 'finite', 'pos_inf', or 'neg_inf'; "
            f"got {threshold_kind!r}."
        )

    hex_val: float | None = None
    if threshold_hex is not None:
        if not isinstance(threshold_hex, str):
            raise ValueError("threshold_hex must be a string or null.")
        try:
            hex_val = float.fromhex(threshold_hex)
        except ValueError as exc:
            raise ValueError(f"Invalid threshold_hex {threshold_hex!r}.") from exc
        if not math.isfinite(hex_val):
            raise ValueError("finite threshold_hex must decode to a finite float.")

    num_val: float | None = None
    if threshold is not None:
        num_val = float(as_finite_scalar("threshold", threshold))

    if hex_val is not None and num_val is not None:
        # Exact float64 equality: a one-ULP difference can flip tie exclusion
        # between consumers that read the numeric field and those that read hex.
        if hex_val != num_val:
            raise ValueError(
                "threshold and threshold_hex disagree; artifact may have been "
                "modified inconsistently."
            )
        return np.float64(hex_val)
    if hex_val is not None:
        return np.float64(hex_val)
    if num_val is not None:
        return np.float64(num_val)
    raise ValueError(
        "finite threshold requires at least one of threshold or threshold_hex."
    )


def validate_result_scope(result: ConformalResult) -> np.ndarray:
    """Validate a native result and return its calibration scores."""
    if result.calib_scores is None:
        raise ValueError(
            "result is missing calib_scores. Run score_samples() or "
            "compute_p_values() first."
        )
    if result.test_weights is not None or result.calib_weights is not None:
        raise ValueError("fpr_bounds() supports only unweighted calibration scores.")
    provenance = parse_result_provenance(result)
    validate_scope(provenance, procedure="fpr_bounds")
    return as_calibration_scores("result.calib_scores", result.calib_scores)


@dataclass(frozen=True, slots=True)
class KSBand:
    """Prepared finite-sample one-sided KS configuration."""

    n_calibration: int
    confidence: float
    critical_value: float


def prepare_ks_band(
    *,
    n_calibration: int,
    confidence: float,
) -> KSBand:
    """Prepare a deterministic finite-sample one-sided KS critical value.

    The continuous-score KS distribution gives exact simultaneous coverage;
    for discrete scores, the same cutoff is conservative.
    """
    n_calibration = validate_positive_integer("n_calibration", n_calibration)
    confidence = validate_probability("confidence", confidence)
    critical_value = float(ksone.ppf(confidence, n_calibration))
    if not np.isfinite(critical_value) or not 0.0 <= critical_value <= 1.0:
        raise RuntimeError(
            "Could not compute a finite one-sided KS critical value in [0, 1]."
        )
    return KSBand(
        n_calibration=n_calibration,
        confidence=confidence,
        critical_value=critical_value,
    )


def upper_bound(
    alarm_counts: np.ndarray,
    *,
    thresholds: np.ndarray,
    n_calibration: int,
    critical_value: float,
) -> np.ndarray:
    """Bound inclusive tails, with exact zero for the empty rule at +inf."""
    empirical_fpr = alarm_counts.astype(float) / n_calibration
    return np.where(
        np.isposinf(thresholds), 0.0, np.minimum(1.0, empirical_fpr + critical_value)
    )


__all__ = [
    "THRESHOLD_SCHEMA_VERSION",
    "KSBand",
    "ThresholdKind",
    "as_calibration_scores",
    "as_finite_scalar",
    "as_scores",
    "as_threshold_query",
    "decode_threshold_value",
    "encode_threshold_value",
    "normalize_export_polarity",
    "polarity_to_str",
    "prepare_ks_band",
    "upper_bound",
    "validate_json_metadata",
    "validate_result_scope",
    "validate_target_fpr",
    "validate_unit_interval",
]
