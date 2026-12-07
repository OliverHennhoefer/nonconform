"""Mathematical utilities for nonconform.

This module provides aggregation, metrics, and statistical utilities
used throughout the package.
"""

from typing import Literal, assert_never, cast, get_args

import numpy as np

AggregationMethod = Literal["mean", "median", "minimum", "maximum"]
BootstrapAggregationMethod = Literal["mean", "median"]
_AGGREGATION_METHODS = get_args(AggregationMethod)
_BOOTSTRAP_AGGREGATION_METHODS = get_args(BootstrapAggregationMethod)


def normalize_aggregation_method(method: str) -> AggregationMethod:
    """Normalize and validate a general aggregation method string."""
    if not isinstance(method, str):
        raise TypeError(
            f"aggregation method must be a string, got {type(method).__name__}."
        )
    normalized = method.strip().lower()
    if normalized not in _AGGREGATION_METHODS:
        valid_methods = ", ".join(_AGGREGATION_METHODS)
        raise ValueError(
            f"Unsupported aggregation method: {method!r}. "
            f"Valid methods are: {valid_methods}."
        )
    return cast(AggregationMethod, normalized)


def normalize_bootstrap_aggregation_method(method: str) -> BootstrapAggregationMethod:
    """Normalize and validate a bootstrap aggregation method string."""
    normalized = normalize_aggregation_method(method)
    if normalized not in _BOOTSTRAP_AGGREGATION_METHODS:
        valid_methods = ", ".join(_BOOTSTRAP_AGGREGATION_METHODS)
        raise ValueError(
            f"Unsupported bootstrap aggregation method: {method!r}. "
            f"Valid methods are: {valid_methods}."
        )
    return cast(BootstrapAggregationMethod, normalized)


def aggregate(method: str, scores: np.ndarray) -> np.ndarray:
    """Aggregate anomaly scores using a specified method.

    Applies a chosen aggregation technique to a 2D array of anomaly scores,
    where each row represents scores from a different model and each column
    corresponds to a data sample.

    Args:
        method: The aggregation method to apply.
        scores: A 2D array of anomaly scores. Rows = different models,
            columns = data samples. Aggregation is performed along axis=0.

    Returns:
        Array of aggregated anomaly scores with length equal to number
        of columns in input.

    Raises:
        ValueError: If the method is not a supported aggregation type.

    Examples:
        >>> import numpy as np
        >>> from nonconform.metrics import aggregate
        >>> scores = np.array([[1, 2, 3], [4, 5, 6]])
        >>> aggregate("mean", scores)
        array([2.5, 3.5, 4.5])
    """
    normalized = normalize_aggregation_method(method)
    match normalized:
        case "mean":
            return np.mean(scores, axis=0)
        case "median":
            return np.median(scores, axis=0)
        case "minimum":
            return np.min(scores, axis=0)
        case "maximum":
            return np.max(scores, axis=0)
    assert_never(normalized)


def false_discovery_rate(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Calculate the realized false discovery proportion for one labeled family.

    The returned quantity is ``FP / (FP + TP)`` for the supplied realization.
    Its expectation over repeated testing families is the false discovery rate
    (FDR). The function name is retained for public API compatibility.

    If there are no predicted positives, this function returns a realized FDP
    of 0.0.

    Args:
        y: True binary labels (1 = positive/anomaly, 0 = negative/normal).
        y_hat: Predicted binary labels.

    Returns:
        The realized false discovery proportion.

    Examples:
        >>> import numpy as np
        >>> from nonconform.metrics import false_discovery_rate
        >>> y = np.array([1, 0, 1, 0])
        >>> y_hat = np.array([1, 1, 0, 0])  # 1 TP, 1 FP
        >>> float(false_discovery_rate(y, y_hat))
        0.5
    """
    y_true = np.asarray(y, dtype=bool)
    y_pred = np.asarray(y_hat, dtype=bool)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            "y and y_hat must have the same shape, "
            f"got {y_true.shape} and {y_pred.shape}."
        )

    true_positives = np.sum(y_pred & y_true)
    false_positives = np.sum(y_pred & ~y_true)

    total_predicted_positives = true_positives + false_positives

    if total_predicted_positives == 0:
        return 0.0

    return float(false_positives / total_predicted_positives)


def statistical_power(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Calculate realized recall (true positive rate) for one labeled family.

    The returned quantity is ``TP / (TP + FN)`` for the supplied realization.
    Its expectation under a specified data-generating process is statistical
    power. The function name is retained for public API compatibility.

    If there are no actual positives, this function returns a realized true
    positive rate of 0.0.

    Args:
        y: True binary labels (1 = positive/anomaly, 0 = negative/normal).
        y_hat: Predicted binary labels.

    Returns:
        The realized true positive rate.

    Examples:
        >>> import numpy as np
        >>> from nonconform.metrics import statistical_power
        >>> y = np.array([1, 0, 1, 0])
        >>> y_hat = np.array([1, 1, 0, 0])  # 1 TP, 1 FN
        >>> float(statistical_power(y, y_hat))
        0.5
    """
    y_bool = np.asarray(y, dtype=bool)
    y_hat_bool = np.asarray(y_hat, dtype=bool)
    if y_bool.shape != y_hat_bool.shape:
        raise ValueError(
            "y and y_hat must have the same shape, "
            f"got {y_bool.shape} and {y_hat_bool.shape}."
        )

    true_positives = np.sum(y_bool & y_hat_bool)
    false_negatives = np.sum(y_bool & ~y_hat_bool)
    total_actual_positives = true_positives + false_negatives

    if total_actual_positives == 0:
        return 0.0

    return float(true_positives / total_actual_positives)


__all__ = [
    "AggregationMethod",
    "BootstrapAggregationMethod",
    "aggregate",
    "false_discovery_rate",
    "normalize_aggregation_method",
    "normalize_bootstrap_aggregation_method",
    "statistical_power",
]
