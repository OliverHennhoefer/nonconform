"""Discovery feasibility planning and bottleneck diagnostics.

This module implements label-free setup feasibility checks and labeled
validation bottleneck attribution for conformal anomaly detection, following
the scoring--calibration--selection framework of Hennhöfer and Preisach
(arXiv:2603.23205v2).

Without labeled anomalies, diagnostics can establish **necessary conditions and
perfect-separation ceilings** that rule out a configuration before or after
fitting, but cannot confirm that a power target will be met. With a held-out
labeled validation batch, :func:`diagnose_bottleneck` compares the setup
ceiling, tail recall at the anomaly-supported false-positive rate
``alpha * m1 / m``, realized power, and principled alternative procedures on
the same frozen scores.

Note:
    Do not tune ``alpha``, switch procedures, or change detectors on the same
    evaluation batch after inspecting its diagnostic output; doing so breaks
    finite-sample error-control guarantees on that batch. Use diagnostics to
    guide design decisions on fresh data.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, ksone

from ._internal import Pruning, TieBreakMode
from ._internal.diagnostics import (
    bh_min_feasible_rank,
    classical_p_min,
    compute_score_tail_metrics,
    conditional_p_grid,
    conditional_p_infimum,
    evaluate_randomized_bh,
    evaluate_wcs_pruning,
    evaluate_weighted_randomized_wcs,
    exact_bh_power_ceiling,
    exact_classical_k_min,
    min_calib_for_bh,
    min_calib_for_fpr,
    storey_min_null_proportion,
    weighted_weight_diagnostics,
)
from ._internal.math_utils import false_discovery_rate, statistical_power
from ._internal.p_value_selection import adjusted_p_values, normalize_method
from ._internal.validation import (
    validate_positive_integer,
    validate_probability,
)

if TYPE_CHECKING:
    from nonconform.detector import ConformalDetector
    from nonconform.scoring import BaseEstimation

BottleneckKind = Literal[
    "none",
    "setup",
    "scoring",
    "polarity",
    "calibration_or_procedure",
    "mixed",
]

_POLARITY_AUROC_THRESHOLD = 0.35
_HIGH_AUROC_CONTRAST_THRESHOLD = 0.85


@dataclass(frozen=True, slots=True)
class SetupDiagnostics:
    """Label-free discovery feasibility summary for a conformal setup.

    Attributes:
        regime: Concise identifier of the evaluated calibration/selection
            regime (for example ``"split_bh"``, ``"conditional_bh"``,
            ``"grouped_bh"``, ``"weighted_wcs"``, ``"derandomized_ebh"``).
        n_calib: Number of calibration scores (per split for
            ``DerandomizedSplits``).
        n_test: Number of observations in the test batch.
        alpha: Nominal FDR target level in ``(0, 1)``.
        n_anomalies: Assumed number of anomalies in the batch, if supplied.
        p_min: Minimum attainable conformal p-value on the discrete grid, or
            ``None`` when no fixed positive floor applies (randomized or
            ``Probabilistic``).
        k_min: Smallest feasible BH or e-BH rank ``k`` for the grid floor, or
            ``None`` when no fixed floor applies. For weighted mode, this is a
            BH-style self-atom marker rather than an exact WCS boundary.
        any_rank_feasible: Whether at least one rank ``k <= n_test`` clears
            the floor, or ``None`` when no fixed floor applies.
        delta_bh: Rank-resolution ratio ``p_min / (alpha * m1 / m)`` when
            ``n_anomalies`` is supplied and a fixed floor applies. Values
            ``<= 1`` mean ``m1`` anomalies at the floor can force a BH crossing
            on their own; values ``> 1`` do not strictly rule out null-assisted
            crossings.
        power_ceiling: Exact finite-sample perfect-separation BH power ceiling
            (Corollary 2 of Hennhöfer and Preisach, arXiv:2603.23205v2) when
            the reference split-conformal BH or ``ConditionalEmpirical`` model
            applies and ``n_anomalies`` is supplied; ``None`` otherwise.
        min_calibration_size: Smallest calibration size making rank
            ``n_anomalies`` (or ``1`` if omitted) feasible under the configured
            estimator, or ``None`` when not applicable.
        fpr_floor: Minimum finite-threshold FPR upper bound
            ``ksone.ppf(confidence, n_calib)`` for unweighted ``Split``
            calibration, or ``None`` otherwise.
        effective_sample_size: Kish effective sample size ``n_eff`` of
            calibration weights in weighted mode, or ``None``.
        weighted_p_min_summary: Summary statistics of test-specific weighted
            self-atoms ``w_j / (sum(w_cal) + w_j)`` and calibration weight
            concentration in weighted mode, or ``None``.
        group_diagnostics: Per-group feasibility breakdown (``n_calib``,
            ``p_min``, ``k_min``, ``any_rank_feasible``,
            ``single_discovery_feasible``) in group-conditional mode, or
            ``None``.
        notes: Honest statistical caveats and interpretation guidance.
    """

    regime: str
    n_calib: int
    n_test: int
    alpha: float
    n_anomalies: int | None
    p_min: float | None
    k_min: int | None
    any_rank_feasible: bool | None
    delta_bh: float | None
    power_ceiling: float | None
    min_calibration_size: int | None
    fpr_floor: float | None
    effective_sample_size: float | None = None
    weighted_p_min_summary: dict[str, float] | None = None
    group_diagnostics: dict[Any, dict[str, float | int | bool]] | None = None
    notes: tuple[str, ...] = ()

    def summary(self) -> str:
        """Return a concise human-readable setup feasibility report."""
        lines = [
            f"SetupDiagnostics(regime={self.regime!r}, n_calib={self.n_calib}, "
            f"n_test={self.n_test}, alpha={self.alpha:g}"
            + (f", n_anomalies={self.n_anomalies})" if self.n_anomalies else ")")
        ]
        if self.p_min is not None:
            lines.append(
                f"  p_min={self.p_min:.4g}, k_min={self.k_min}, "
                f"any_rank_feasible={self.any_rank_feasible}"
            )
        if self.delta_bh is not None:
            ceiling_str = (
                f", power_ceiling={self.power_ceiling:.3f}"
                if self.power_ceiling is not None
                else ""
            )
            lines.append(f"  delta_bh={self.delta_bh:.3g}{ceiling_str}")
        if self.min_calibration_size is not None:
            target_k = 1 if self.n_anomalies is None else self.n_anomalies
            lines.append(
                f"  min_calibration_size (for k={target_k}): "
                f"{self.min_calibration_size}"
            )
        if self.fpr_floor is not None:
            lines.append(f"  fpr_bounds finite-threshold floor: {self.fpr_floor:.4f}")
        if (
            self.effective_sample_size is not None
            and self.weighted_p_min_summary is not None
        ):
            w = self.weighted_p_min_summary
            lines.append(
                f"  weights: n_eff={self.effective_sample_size:.1f} "
                f"({100.0 * w['effective_sample_size_ratio']:.1f}% of n_calib), "
                f"median p_min_w={w['median']:.4g}, max p_min_w={w['max']:.4g}, "
                f"above alpha/m={100.0 * w['fraction_above_alpha_over_m']:.1f}%"
            )
        if self.group_diagnostics is not None:
            blocked = [
                repr(g)
                for g, info in self.group_diagnostics.items()
                if not info["single_discovery_feasible"]
            ]
            lines.append(
                f"  groups: {len(self.group_diagnostics)} evaluated"
                + (
                    f"; single-discovery floor-blocked: {', '.join(blocked[:5])}"
                    if blocked
                    else "; all groups single-discovery feasible"
                )
            )
        for note in self.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class AlternativeOutcome:
    """Realized validation performance of an alternative procedure on frozen scores."""

    name: str
    power: float
    fdp: float
    n_selected: int
    guarantee: str


@dataclass(frozen=True, slots=True)
class BottleneckDiagnostics:
    """Labeled validation diagnosis separating setup limits from detector weakness.

    Attributes:
        setup: Underlying label-free setup diagnostics for this batch size and
            observed anomaly count.
        bottleneck: Primary attribution among ``"none"``, ``"setup"``,
            ``"scoring"``, ``"polarity"``, ``"calibration_or_procedure"``, and
            ``"mixed"``.
        target_power: Reference power target used for attribution.
        realized_power: Realized true positive rate of the current configuration.
        realized_fdp: Realized false discovery proportion of the current
            configuration.
        n_selected: Number of observations flagged by the current configuration.
        auroc: ROC-AUC of raw detector scores on the validation batch, or
            ``None`` if validation contains no inliers.
        tail_recall: Anomaly recall above the ``(1 - alpha * pi1)`` inlier
            score quantile—the tail region that governs BH power—or ``None`` if
            validation contains no inliers.
        tail_fpr: Anomaly-supported false-positive rate ``alpha * m1 / m``.
        fraction_above_calib_max: Fraction of validation anomalies scoring
            strictly above the largest calibration score.
        fraction_at_calib_max: Fraction of validation anomalies tied at the
            largest calibration score.
        calib_max_tie_count: Count of calibration scores equal to the largest
            calibration score (values ``> 1`` indicate top-end score ties).
        alternatives: Counterfactual outcomes for principled alternative
            procedures evaluated on the same frozen scores.
        recommendations: Concrete, statistically honest next steps.
    """

    setup: SetupDiagnostics
    bottleneck: BottleneckKind
    target_power: float
    realized_power: float
    realized_fdp: float
    n_selected: int
    auroc: float | None
    tail_recall: float | None
    tail_fpr: float | None
    fraction_above_calib_max: float
    fraction_at_calib_max: float
    calib_max_tie_count: int
    alternatives: tuple[AlternativeOutcome, ...]
    recommendations: tuple[str, ...]

    def to_frame(self) -> pd.DataFrame:
        """Return a DataFrame comparing the current configuration and alternatives."""
        rows = [
            {
                "procedure": "current",
                "power": self.realized_power,
                "fdp": self.realized_fdp,
                "n_selected": self.n_selected,
                "guarantee": f"Current detector configuration ({self.setup.regime})",
            }
        ]
        for alt in self.alternatives:
            rows.append(
                {
                    "procedure": alt.name,
                    "power": alt.power,
                    "fdp": alt.fdp,
                    "n_selected": alt.n_selected,
                    "guarantee": alt.guarantee,
                }
            )
        return pd.DataFrame(rows)

    def summary(self) -> str:
        """Return a concise human-readable bottleneck diagnosis report."""
        lines = [
            f"BottleneckDiagnostics(bottleneck={self.bottleneck!r}, "
            f"power={self.realized_power:.3f}, fdp={self.realized_fdp:.3f}, "
            f"n_selected={self.n_selected}, target_power={self.target_power:.2f})"
        ]
        score_parts = []
        if self.auroc is not None:
            score_parts.append(f"AUROC={self.auroc:.3f}")
        if self.tail_recall is not None and self.tail_fpr is not None:
            score_parts.append(
                f"tail_recall@{self.tail_fpr:.4g}={self.tail_recall:.3f}"
            )
        score_parts.append(
            f"above_calib_max={100.0 * self.fraction_above_calib_max:.1f}%"
        )
        if self.calib_max_tie_count > 1:
            score_parts.append(
                f"at_calib_max={100.0 * self.fraction_at_calib_max:.1f}% "
                f"(calib_max_ties={self.calib_max_tie_count})"
            )
        lines.append("  scores: " + ", ".join(score_parts))
        if self.setup.power_ceiling is not None:
            lines.append(
                f"  setup ceiling: power_ceiling={self.setup.power_ceiling:.3f} "
                f"(k_min={self.setup.k_min}, delta_bh={self.setup.delta_bh:.3g})"
            )
        elif self.setup.k_min is not None:
            lines.append(
                f"  setup: p_min={self.setup.p_min}, k_min={self.setup.k_min}, "
                f"any_rank_feasible={self.setup.any_rank_feasible}"
            )
        if self.alternatives:
            lines.append("  alternatives (same frozen scores):")
            for alt in self.alternatives:
                lines.append(
                    f"    - {alt.name}: power={alt.power:.3f}, fdp={alt.fdp:.3f}, "
                    f"n_selected={alt.n_selected} [{alt.guarantee}]"
                )
        for rec in self.recommendations:
            lines.append(f"  recommendation: {rec}")
        return "\n".join(lines)


def power_ceiling(
    n_calib: int,
    n_test: int,
    n_anomalies: int,
    alpha: float = 0.05,
    *,
    estimation: BaseEstimation | None = None,
) -> float:
    """Compute the exact finite-sample BH power ceiling under perfect separation.

    Returns the exact average BH power when all ``n_anomalies`` anomalous test
    observations attain the smallest conformal p-value on the grid, while the
    remaining ``n_test - n_anomalies`` inliers and ``n_calib`` calibration
    points have continuous i.i.d. scores. This bounds the average power of
    every scoring function in the reference model (Corollary 2 of Hennhöfer
    and Preisach, arXiv:2603.23205v2).

    Supports ordinary classical ``Empirical()`` (default when ``estimation`` is
    ``None``) and ``ConditionalEmpirical`` with ``tie_break="classical"``.

    Args:
        n_calib: Number of calibration observations.
        n_test: Total number of test observations in the batch.
        n_anomalies: Number of anomalous observations in the test batch.
        alpha: Nominal BH FDR level in ``(0, 1)``. Defaults to ``0.05``.
        estimation: Optional p-value estimator. Defaults to classical
            ``Empirical()``.

    Returns:
        Exact upper bound on average BH power in ``[0, 1]``.
    """
    from nonconform.scoring import ConditionalEmpirical, Empirical

    if estimation is None or (
        type(estimation) is Empirical
        and estimation._tie_break is TieBreakMode.CLASSICAL
    ):
        return exact_bh_power_ceiling(n_calib, n_test, n_anomalies, alpha)

    if isinstance(estimation, ConditionalEmpirical):
        if estimation._tie_break is not TieBreakMode.CLASSICAL:
            raise ValueError(
                "power_ceiling() requires tie_break='classical' for "
                "ConditionalEmpirical."
            )
        grid = conditional_p_grid(n_calib, estimation, single_floor=False)
        return exact_bh_power_ceiling(n_calib, n_test, n_anomalies, alpha, p_grid=grid)

    raise ValueError(
        "power_ceiling() supports classical Empirical() or ConditionalEmpirical(); "
        f"got {type(estimation).__name__}."
    )


def min_calibration_size(
    *,
    n_test: int | None = None,
    alpha: float = 0.05,
    n_anomalies: int = 1,
    estimation: BaseEstimation | None = None,
    target_fpr: float | None = None,
    confidence: float = 0.95,
) -> int:
    """Compute the minimum calibration size needed for a target discovery setup.

    Supports two mutually exclusive planning modes:

    - **Batch FDR mode** (supply ``n_test``): smallest ``n_calib >= 1`` such
      that ``n_anomalies`` anomalies attaining the conformal floor can force a
      BH crossing on their own (``p_min(n) <= alpha * n_anomalies / n_test``,
      i.e., ``delta_bh <= 1``). Supports classical ``Empirical()`` and
      ``ConditionalEmpirical`` with ``method`` in
      ``{"simes", "dkwm", "asymptotic"}``.
    - **Raw-score FPR certificate mode** (supply ``target_fpr``): smallest
      ``n_calib >= 1`` such that ``FPRCertificate.threshold_for(target_fpr)``
      is finite at the given ``confidence``.

    Args:
        n_test: Batch size for batch FDR planning. Mutually exclusive with
            ``target_fpr``.
        alpha: Nominal FDR target in ``(0, 1)``. Used with ``n_test``.
        n_anomalies: Assumed number of anomalies in the batch. Defaults to ``1``
            (feasibility of discovering an isolated anomaly).
        estimation: Optional p-value estimator for batch FDR planning.
        target_fpr: Target false-positive rate in ``(0, 1)`` for
            ``FPRCertificate`` planning. Mutually exclusive with ``n_test``.
        confidence: Simultaneous coverage probability in ``(0, 1)`` for
            ``FPRCertificate`` planning. Defaults to ``0.95``.

    Returns:
        Smallest positive integer calibration size meeting the condition.
    """
    if (n_test is None) == (target_fpr is None):
        raise ValueError(
            "Specify exactly one of n_test (for BH planning) or "
            "target_fpr (for FPRCertificate planning)."
        )
    if target_fpr is not None:
        return min_calib_for_fpr(target_fpr, confidence=confidence)
    assert n_test is not None
    return min_calib_for_bh(
        n_test,
        alpha,
        n_anomalies=n_anomalies,
        estimation=estimation,
    )


def _resolve_anomaly_count(
    n_test: int,
    n_anomalies: int | None,
    prevalence: float | None,
) -> int | None:
    if n_anomalies is not None and prevalence is not None:
        raise ValueError("Specify at most one of n_anomalies or prevalence.")
    if prevalence is not None:
        if isinstance(prevalence, bool | np.bool_):
            raise ValueError("prevalence must be in (0, 1].")
        prev = float(prevalence)
        if not np.isfinite(prev) or not (0.0 < prev <= 1.0):
            raise ValueError(f"prevalence must be in (0, 1], got {prevalence!r}.")
        return max(1, min(n_test, round(prev * n_test)))
    if n_anomalies is not None:
        m1 = validate_positive_integer("n_anomalies", n_anomalies)
        if m1 > n_test:
            raise ValueError(f"n_anomalies ({m1}) cannot exceed n_test ({n_test}).")
        return m1
    return None


@contextmanager
def _preserve_detector_state(detector: ConformalDetector) -> Iterator[None]:
    """Keep all mutable inference caches untouched during diagnostics.

    Weighted diagnostics may refit weights on the diagnostic batch, which
    calls ``weight_estimator.fit()``. The user's estimator is swapped for a
    deep copy for the duration, so its fitted state (and any batch signature
    it stores) stays bound to the batch the user prepared.
    """
    saved = (
        detector._last_result,
        detector._last_selection_result,
        detector._prepared_weights,
        detector.weight_estimator,
    )
    if detector.weight_estimator is not None:
        detector.weight_estimator = deepcopy(detector.weight_estimator)
    try:
        yield
    finally:
        (
            detector._last_result,
            detector._last_selection_result,
            detector._prepared_weights,
            detector.weight_estimator,
        ) = saved


def diagnose_setup(
    detector: ConformalDetector | None = None,
    *,
    n_calib: int | None = None,
    n_test: int | None = None,
    alpha: float = 0.05,
    n_anomalies: int | None = None,
    prevalence: float | None = None,
    method: Literal["bh", "storey"] = "bh",
    estimation: BaseEstimation | None = None,
    x_test: pd.DataFrame | pd.Series | np.ndarray | None = None,
    groups: Any = None,
    confidence: float = 0.95,
    refit_weights: bool = True,
) -> SetupDiagnostics:
    """Audit label-free discovery feasibility before or after fitting.

    Can be called standalone from raw counts ``(n_calib, n_test, alpha)``
    before fitting any detector, or with a fitted :class:`ConformalDetector`
    to inspect its exact strategy, estimator, group sizes, or importance
    weights. Never uses labels and never mutates the detector.

    Args:
        detector: Optional fitted ``ConformalDetector``. Mutually exclusive
            with ``n_calib`` and ``estimation``.
        n_calib: Calibration sample size for standalone planning.
        n_test: Test batch size. Optional when ``x_test`` is supplied.
        alpha: Nominal FDR target level in ``(0, 1)``. Defaults to ``0.05``.
        n_anomalies: Optional assumed number of anomalies in the batch.
        prevalence: Optional assumed anomaly prevalence in ``(0, 1]``. Mutually
            exclusive with ``n_anomalies``.
        method: Selection rule ``"bh"`` or ``"storey"``. Defaults to ``"bh"``.
        estimation: Optional p-value estimator for standalone planning.
        x_test: Optional test batch covariates (used for batch size and, in
            weighted mode, density-ratio weight diagnostics).
        groups: Optional test group labels for group-conditional detectors.
        confidence: Simultaneous confidence level for the reported
            ``fpr_floor``. Defaults to ``0.95``.
        refit_weights: Whether to fit weights on ``x_test`` in weighted mode.
            Defaults to ``True``.

    Returns:
        An immutable :class:`SetupDiagnostics` summary.
    """
    from nonconform.detector import ConformalDetector, _as_batch_with_index
    from nonconform.resampling import Split
    from nonconform.scoring import Empirical

    alpha_val = validate_probability("alpha", alpha)
    conf_val = validate_probability("confidence", confidence)
    normalized_method = normalize_method(method)

    if x_test is not None:
        x_batch, _ = _as_batch_with_index(x_test)
        inferred_n_test = int(x_batch.shape[0])
        if n_test is not None and n_test != inferred_n_test:
            raise ValueError(
                f"n_test ({n_test}) does not match x_test row count "
                f"({inferred_n_test})."
            )
        m = validate_positive_integer("n_test", inferred_n_test)
    else:
        if n_test is None:
            raise ValueError("Provide either n_test or x_test.")
        x_batch = None
        m = validate_positive_integer("n_test", n_test)

    m1 = _resolve_anomaly_count(m, n_anomalies, prevalence)

    if detector is None:
        if n_calib is None:
            raise ValueError("Provide either a fitted detector or n_calib.")
        n = validate_positive_integer("n_calib", n_calib)
        est = Empirical() if estimation is None else estimation
        return _diagnose_unweighted_setup(
            n_calib=n,
            n_test=m,
            alpha=alpha_val,
            n_anomalies=m1,
            method=normalized_method,
            estimation=est,
            is_split=True,
            is_derandomized=False,
            alpha_bh=None,
            confidence=conf_val,
            group_counts=None,
        )

    if not isinstance(detector, ConformalDetector):
        raise TypeError("detector must be a ConformalDetector instance or None.")
    if n_calib is not None:
        raise ValueError("Pass either detector or n_calib, not both.")
    if estimation is not None:
        raise ValueError("Pass either detector or estimation, not both.")

    calibration = detector._require_calibration()
    n = int(calibration.scores.shape[-1])
    is_split = isinstance(detector.strategy, Split)
    is_derandomized = bool(detector.strategy._uses_e_values)

    if detector._is_weighted_mode:
        weights: tuple[np.ndarray, np.ndarray] | None = None
        with _preserve_detector_state(detector):
            if x_batch is not None:
                checked = detector._check_batch(x_batch)
                from ._internal.provenance import batch_signature

                sig = batch_signature(checked)
                weights = detector._resolve_weights(
                    checked, refit_weights=refit_weights, test_batch_signature=sig
                )
            elif detector._prepared_weights is not None:
                weights = detector._prepared_weights.copy_arrays()
        return _diagnose_weighted_setup(
            detector=detector,
            n_calib=n,
            n_test=m,
            alpha=alpha_val,
            n_anomalies=m1,
            weights=weights,
        )

    group_counts: dict[Any, int] | None = None
    if calibration.groups is not None:
        cal_groups = calibration.groups
        counts = cal_groups.counts
        if groups is not None:
            codes = cal_groups.encode(groups, n_rows=m)
            seen = np.unique(codes)
            group_counts = {
                cal_groups.labels[int(code)]: int(counts[int(code)]) for code in seen
            }
        else:
            group_counts = {
                cal_groups.labels[idx]: int(counts[idx])
                for idx in range(len(cal_groups.labels))
            }

    alpha_bh = getattr(detector.strategy, "alpha_bh", None) if is_derandomized else None
    return _diagnose_unweighted_setup(
        n_calib=n,
        n_test=m,
        alpha=alpha_val,
        n_anomalies=m1,
        method=normalized_method,
        estimation=detector.estimation,
        is_split=is_split,
        is_derandomized=is_derandomized,
        alpha_bh=alpha_bh,
        confidence=conf_val,
        group_counts=group_counts,
    )


def _diagnose_weighted_setup(
    *,
    detector: ConformalDetector,
    n_calib: int,
    n_test: int,
    alpha: float,
    n_anomalies: int | None,
    weights: tuple[np.ndarray, np.ndarray] | None,
) -> SetupDiagnostics:
    from nonconform.scoring import Empirical, Probabilistic

    notes: list[str] = [
        "Effective sample size (n_eff) and weighted self-atoms p_min_w are "
        "descriptive markers, not exact WCS rejection boundaries "
        "(Hennhöfer & Preisach, arXiv:2603.23205v2)."
    ]
    n_eff: float | None = None
    w_summary: dict[str, float] | None = None
    k_min: int | None = None
    any_feasible: bool | None = None
    p_min_val: float | None = None

    if weights is not None:
        w_cal, w_test = weights
        n_eff, w_summary, marker_k_min, marker_any = weighted_weight_diagnostics(
            w_cal, w_test, alpha=alpha
        )
        if (
            isinstance(detector.estimation, Empirical)
            and detector.estimation._tie_break is TieBreakMode.CLASSICAL
        ):
            p_min_val = w_summary["median"]
            k_min = marker_k_min
            any_feasible = marker_any
        elif isinstance(detector.estimation, Empirical):
            notes.append(
                "Randomized weighted p-values have no hard floor, but for "
                "cutoffs t <= p_min_w an isolated oracle score clears t with "
                "conditional probability at most t / p_min_w."
            )
    else:
        notes.append(
            "Pass x_test (or call prepare_weights_for first) to evaluate "
            "n_eff and test-specific weighted self-atoms."
        )

    if isinstance(detector.estimation, Probabilistic):
        regime = "weighted_probabilistic"
        notes.append("Probabilistic (KDE) p-values have no finite-sample guarantee.")
    elif (
        isinstance(detector.estimation, Empirical)
        and detector.estimation._tie_break is TieBreakMode.RANDOMIZED
    ):
        regime = "randomized_wcs"
    else:
        regime = "weighted_wcs"

    return SetupDiagnostics(
        regime=regime,
        n_calib=n_calib,
        n_test=n_test,
        alpha=alpha,
        n_anomalies=n_anomalies,
        p_min=p_min_val,
        k_min=k_min,
        any_rank_feasible=any_feasible,
        delta_bh=None,
        power_ceiling=None,
        min_calibration_size=None,
        fpr_floor=None,
        effective_sample_size=n_eff,
        weighted_p_min_summary=w_summary,
        group_diagnostics=None,
        notes=tuple(notes),
    )


def _diagnose_unweighted_setup(
    *,
    n_calib: int,
    n_test: int,
    alpha: float,
    n_anomalies: int | None,
    method: Literal["bh", "storey"],
    estimation: BaseEstimation,
    is_split: bool,
    is_derandomized: bool,
    alpha_bh: float | None,
    confidence: float,
    group_counts: dict[Any, int] | None,
) -> SetupDiagnostics:
    from nonconform.scoring import ConditionalEmpirical, Empirical, Probabilistic

    notes: list[str] = []
    fpr_floor: float | None = (
        float(ksone.ppf(confidence, n_calib))
        if is_split and group_counts is None and not is_derandomized
        else None
    )

    if is_derandomized:
        p_min = classical_p_min(n_calib)
        k_min = exact_classical_k_min(n_calib, n_test, alpha)
        any_feasible = k_min <= n_test
        target_k = 1 if n_anomalies is None else n_anomalies
        delta_bh = (
            None if n_anomalies is None else p_min / (alpha * n_anomalies / n_test)
        )
        min_n = min_calib_for_bh(n_test, alpha, n_anomalies=target_k)
        eff_alpha_bh = alpha / 10.0 if alpha_bh is None else alpha_bh
        notes.append(
            f"DerandomizedSplits achieves per-split e_max = n_calib + 1 = "
            f"{n_calib + 1} only when 0 calibration scores exceed the anomalies; "
            f"once any calibration score exceeds them, the inner threshold "
            f"alpha_bh = {eff_alpha_bh:.3g} requires roughly "
            f"m / (n_calib * alpha_bh) = {n_test / (n_calib * eff_alpha_bh):.1f} "
            "anomalies per split."
        )
        return SetupDiagnostics(
            regime="derandomized_ebh",
            n_calib=n_calib,
            n_test=n_test,
            alpha=alpha,
            n_anomalies=n_anomalies,
            p_min=p_min,
            k_min=k_min,
            any_rank_feasible=any_feasible,
            delta_bh=delta_bh,
            power_ceiling=None,
            min_calibration_size=min_n,
            fpr_floor=None,
            notes=tuple(notes),
        )

    if group_counts is not None:
        group_info: dict[Any, dict[str, float | int | bool]] = {}
        for label, count in group_counts.items():
            g_p_min = classical_p_min(count)
            g_k_min = exact_classical_k_min(count, n_test, alpha)
            group_info[label] = {
                "n_calib": count,
                "p_min": g_p_min,
                "k_min": g_k_min,
                "any_rank_feasible": g_k_min <= n_test,
                "single_discovery_feasible": g_k_min == 1,
            }
        max_group_n = max(group_counts.values())
        p_min = classical_p_min(max_group_n)
        k_min = exact_classical_k_min(max_group_n, n_test, alpha)
        notes.append(
            "Group-conditional p-values rank each point inside its own group, "
            "while BH runs once across the full batch of size n_test. Small "
            "groups can suffer resolution collapse even when total n_calib is "
            "large."
        )
        return SetupDiagnostics(
            regime="grouped_bh",
            n_calib=n_calib,
            n_test=n_test,
            alpha=alpha,
            n_anomalies=n_anomalies,
            p_min=p_min,
            k_min=k_min,
            any_rank_feasible=k_min <= n_test,
            delta_bh=None,
            power_ceiling=None,
            min_calibration_size=min_calib_for_bh(n_test, alpha, n_anomalies=1),
            fpr_floor=None,
            group_diagnostics=group_info,
            notes=tuple(notes),
        )

    if isinstance(estimation, Probabilistic):
        notes.append(
            "Probabilistic (KDE) estimation removes the discrete p-value floor "
            "but carries no finite-sample validity guarantee."
        )
        return SetupDiagnostics(
            regime="probabilistic",
            n_calib=n_calib,
            n_test=n_test,
            alpha=alpha,
            n_anomalies=n_anomalies,
            p_min=None,
            k_min=None,
            any_rank_feasible=None,
            delta_bh=None,
            power_ceiling=None,
            min_calibration_size=None,
            fpr_floor=fpr_floor,
            notes=tuple(notes),
        )

    # Storey can only make discovery easier than BH through pi0_hat < 1, so
    # feasibility uses the smallest null proportion the estimator can return.
    # This keeps any_rank_feasible=False a hard impossibility for Storey too.
    pi0_floor = (
        storey_min_null_proportion(n_calib, n_test) if method == "storey" else 1.0
    )
    if method == "storey":
        notes.append(
            "Storey-BH feasibility uses the most favorable null-proportion "
            f"estimate pi0_hat = {pi0_floor:.3g} (no p-value at or above "
            "lambda), so k_min is a lower bound; with pi0_hat near 1 the BH "
            "values apply. delta_bh and min_calibration_size refer to plain BH."
        )

    if (
        isinstance(estimation, ConditionalEmpirical)
        and estimation._tie_break is TieBreakMode.RANDOMIZED
    ):
        p_inf = conditional_p_infimum(n_calib, estimation)
        k_min = bh_min_feasible_rank(p_inf * pi0_floor, n_test, alpha)
        any_feasible = k_min <= n_test
        notes.append(
            "Randomized ConditionalEmpirical applies its calibration map after "
            f"randomization, so no p-value can fall below h(0) = {p_inf:.4g}; "
            "p_min is that infimum and k_min the rank it would need."
        )
        if not any_feasible:
            notes.append(
                "No rank is feasible: no discovery is possible for any detector "
                "under this calibration size, delta, and alpha."
            )
        return SetupDiagnostics(
            regime=(
                "conditional_randomized_storey"
                if method == "storey"
                else "conditional_randomized_bh"
            ),
            n_calib=n_calib,
            n_test=n_test,
            alpha=alpha,
            n_anomalies=n_anomalies,
            p_min=p_inf,
            k_min=k_min,
            any_rank_feasible=any_feasible,
            delta_bh=(
                None if n_anomalies is None else p_inf / (alpha * n_anomalies / n_test)
            ),
            power_ceiling=None,
            min_calibration_size=None,
            fpr_floor=fpr_floor,
            notes=tuple(notes),
        )

    if (
        isinstance(estimation, Empirical)
        and estimation._tie_break is TieBreakMode.RANDOMIZED
    ):
        base_floor = classical_p_min(n_calib)
        notes.append(
            "Randomized conformal p-values have no hard floor, but for any "
            f"cutoff t <= 1/(n+1) = {base_floor:.4g} an isolated oracle score "
            "clears t with probability at most (n+1)*t, and decisions depend "
            "on auxiliary randomness."
        )
        return SetupDiagnostics(
            regime="randomized_bh",
            n_calib=n_calib,
            n_test=n_test,
            alpha=alpha,
            n_anomalies=n_anomalies,
            p_min=None,
            k_min=None,
            any_rank_feasible=None,
            delta_bh=None,
            power_ceiling=None,
            min_calibration_size=None,
            fpr_floor=fpr_floor,
            notes=tuple(notes),
        )

    is_conditional = isinstance(estimation, ConditionalEmpirical)
    if is_conditional:
        assert isinstance(estimation, ConditionalEmpirical)
        grid = conditional_p_grid(n_calib, estimation, single_floor=False)
        p_min = float(grid[0])
        k_min = bh_min_feasible_rank(p_min * pi0_floor, n_test, alpha)
    else:
        grid = None
        p_min = classical_p_min(n_calib)
        k_min = (
            bh_min_feasible_rank(p_min * pi0_floor, n_test, alpha)
            if method == "storey"
            else exact_classical_k_min(n_calib, n_test, alpha)
        )

    any_feasible = k_min <= n_test
    delta_bh = None if n_anomalies is None else p_min / (alpha * n_anomalies / n_test)

    ceiling: float | None = None
    if n_anomalies is not None and is_split and method == "bh":
        ceiling = exact_bh_power_ceiling(
            n_calib, n_test, n_anomalies, alpha, p_grid=grid
        )
    elif not is_split:
        notes.append(
            "Resampled strategies (CrossValidation / JackknifeBootstrap) do not "
            "inherit the split-conformal i.i.d. reference model of Corollary 2, "
            "so no exact perfect-separation power ceiling is reported."
        )
    elif method == "storey":
        notes.append(
            "Storey-BH scales BH thresholds by the sample-dependent null "
            "proportion estimate pi0_hat, so the fixed-grid BH power ceiling "
            "does not directly apply."
        )

    target_k = 1 if n_anomalies is None else n_anomalies
    required_n: int | None
    if is_conditional and getattr(estimation, "_method", None) == "mc":
        required_n = None
        notes.append(
            "min_calibration_size is omitted for ConditionalEmpirical("
            "method='mc') because its envelope uses Monte Carlo simulation."
        )
    else:
        try:
            required_n = min_calib_for_bh(
                n_test, alpha, n_anomalies=target_k, estimation=estimation
            )
        except ValueError:
            required_n = None

    if delta_bh is not None and delta_bh > 1.0 and any_feasible:
        notes.append(
            "delta_bh > 1 means the anomalies alone cannot force a BH crossing "
            "at rank m1; discoveries then rely on null support (quantified by "
            "power_ceiling when available)."
        )
    elif not any_feasible:
        notes.append(
            "No rank is feasible: no discovery is possible for any detector "
            "under this calibration size and alpha."
        )

    if is_conditional:
        regime = "conditional_storey" if method == "storey" else "conditional_bh"
    elif not is_split:
        regime = "resampled_storey" if method == "storey" else "resampled_bh"
    else:
        regime = "split_storey" if method == "storey" else "split_bh"

    return SetupDiagnostics(
        regime=regime,
        n_calib=n_calib,
        n_test=n_test,
        alpha=alpha,
        n_anomalies=n_anomalies,
        p_min=p_min,
        k_min=k_min,
        any_rank_feasible=any_feasible,
        delta_bh=delta_bh,
        power_ceiling=ceiling,
        min_calibration_size=required_n,
        fpr_floor=fpr_floor,
        notes=tuple(notes),
    )


def _validate_binary_labels(y: Any, n_rows: int) -> np.ndarray:
    labels = np.asarray(y)
    if labels.ndim != 1 or labels.shape[0] != n_rows:
        raise ValueError(
            f"y must be a 1D binary array with {n_rows} entries; "
            f"got shape {labels.shape}."
        )
    unique = set(np.unique(labels).tolist())
    if not unique.issubset({0, 1, False, True}):
        raise ValueError("y must contain only binary labels (0/1 or False/True).")
    y_bool = labels.astype(bool)
    if not np.any(y_bool):
        raise ValueError(
            "y must contain at least one anomaly (1/True) to diagnose discovery "
            "bottlenecks."
        )
    return y_bool


def diagnose_bottleneck(
    detector: ConformalDetector,
    x: pd.DataFrame | pd.Series | np.ndarray,
    y: np.ndarray | list[int] | list[bool] | pd.Series,
    *,
    alpha: float = 0.05,
    method: Literal["bh", "storey"] = "bh",
    groups: Any = None,
    pruning: Pruning = Pruning.DETERMINISTIC,
    seed: int | None = None,
    refit_weights: bool = True,
    target_power: float = 0.5,
    fpr_confidence: float = 0.95,
) -> BottleneckDiagnostics:
    """Diagnose whether low validation power stems from setup or detector limits.

    Evaluates the fitted detector on a held-out labeled validation batch
    ``(x, y)`` without refitting or mutating ``detector`` (``last_result``,
    ``last_selection_result``, and prepared weights are preserved). Compares
    the setup's perfect-separation ceiling, the detector's tail recall at the
    anomaly-supported FPR ``alpha * m1 / m`` (alongside AUROC), realized power,
    and principled alternative procedures on the exact same frozen scores.

    Args:
        detector: Fitted :class:`ConformalDetector`.
        x: Validation feature batch.
        y: Binary validation labels (``1``/``True`` = anomaly, ``0``/``False``
            = inlier). Must contain at least one anomaly.
        alpha: Nominal FDR target level in ``(0, 1)``. Defaults to ``0.05``.
        method: Selection method ``"bh"`` or ``"storey"`` for standard mode.
            Defaults to ``"bh"``.
        groups: Validation group labels when ``detector`` was fitted with
            groups.
        pruning: WCS pruning mode in weighted mode. Defaults to
            ``Pruning.DETERMINISTIC``.
        seed: Optional random seed for randomized procedures and alternative
            comparisons. Defaults to ``detector.seed``.
        refit_weights: Whether to refit weights on ``x`` in weighted mode.
            Defaults to ``True``.
        target_power: Power target in ``(0, 1]`` used to classify the binding
            bottleneck. Defaults to ``0.5``.
        fpr_confidence: Confidence level used when evaluating the optional
            ``FPRCertificate`` alternative. Defaults to ``0.95``.

    Returns:
        An immutable :class:`BottleneckDiagnostics` report with ``.summary()``
        and ``.to_frame()``.
    """
    from nonconform.detector import ConformalDetector, _as_batch_with_index
    from nonconform.fdr import FPRCertificate
    from nonconform.resampling import Split
    from nonconform.scoring import (
        ConditionalEmpirical,
        Empirical,
        Probabilistic,
        calculate_p_val,
    )

    if not isinstance(detector, ConformalDetector):
        raise TypeError("detector must be a ConformalDetector instance.")
    alpha_val = validate_probability("alpha", alpha)
    fpr_conf = validate_probability("fpr_confidence", fpr_confidence)
    if isinstance(target_power, bool | np.bool_):
        raise ValueError("target_power must be in (0, 1].")
    target_power_val = float(target_power)
    if not np.isfinite(target_power_val) or not (0.0 < target_power_val <= 1.0):
        raise ValueError(f"target_power must be in (0, 1], got {target_power!r}.")
    normalized_method = normalize_method(method)

    calibration = detector._require_calibration()
    x_batch, _ = _as_batch_with_index(x)
    checked_batch = detector._check_batch(x_batch)
    m = int(checked_batch.shape[0])
    y_bool = _validate_binary_labels(y, m)
    m1 = int(np.sum(y_bool))
    effective_seed = detector.seed if seed is None else seed

    is_split = isinstance(detector.strategy, Split)
    is_derandomized = bool(detector.strategy._uses_e_values)

    with _preserve_detector_state(detector):
        if is_derandomized:
            if groups is not None:
                raise ValueError(
                    "groups= is unavailable with DerandomizedSplits, which "
                    "selects with e-values."
                )
            model_scores = detector._score_models(checked_batch)
            selection = detector.strategy._select_e_values(
                model_scores, calibration.scores, alpha=alpha_val
            )
            current_mask = np.asarray(selection.selected, dtype=bool)
            test_scores = np.median(model_scores, axis=0)
            calib_scores_ref = calibration.scores[0]
            weights_pair = None
            current_p_values = None
            kde_support = None
        else:
            sel_kwargs: dict[str, Any] = {
                "alpha": alpha_val,
                "method": normalized_method,
                "pruning": pruning,
                "seed": effective_seed,
                "refit_weights": refit_weights,
                "_warn_empty": False,
            }
            if groups is not None:
                sel_kwargs["groups"] = groups
            current_mask = np.asarray(
                detector._select_batch(checked_batch, **sel_kwargs), dtype=bool
            )
            snapshot = detector._last_result
            assert snapshot is not None and snapshot.test_scores is not None
            test_scores = np.asarray(snapshot.test_scores, dtype=float)
            calib_scores_ref = np.asarray(calibration.scores, dtype=float)
            current_p_values = (
                None
                if snapshot.p_values is None
                else np.asarray(snapshot.p_values, dtype=float)
            )
            weights_pair = (
                (
                    np.asarray(snapshot.calib_weights, dtype=float),
                    np.asarray(snapshot.test_weights, dtype=float),
                )
                if snapshot.calib_weights is not None
                and snapshot.test_weights is not None
                else None
            )
            kde_support = None
            if (
                detector._is_weighted_mode
                and snapshot.metadata
                and "kde" in snapshot.metadata
            ):
                kde_meta = snapshot.metadata["kde"]
                kde_support = (
                    np.asarray(kde_meta["eval_grid"], dtype=float),
                    np.asarray(kde_meta["cdf_values"], dtype=float),
                    float(kde_meta["total_weight"]),
                )

        if detector._is_weighted_mode:
            setup = _diagnose_weighted_setup(
                detector=detector,
                n_calib=int(calibration.scores.shape[-1]),
                n_test=m,
                alpha=alpha_val,
                n_anomalies=m1,
                weights=weights_pair,
            )
        else:
            setup = diagnose_setup(
                detector,
                n_test=m,
                alpha=alpha_val,
                n_anomalies=m1,
                method=normalized_method,
                groups=groups,
                confidence=fpr_conf,
            )

    realized_power = statistical_power(y_bool, current_mask)
    realized_fdp = false_discovery_rate(y_bool, current_mask)
    n_selected = int(np.sum(current_mask))

    tail_fpr = alpha_val * m1 / m
    val_inliers = test_scores[~y_bool]
    val_anomalies = test_scores[y_bool]
    # Pool clean calibration and validation inliers only for unweighted ungrouped
    # Split (same fixed scoring map and inlier law P), improving quantile
    # stability at small alpha * pi1.
    if (
        is_split
        and not detector._is_weighted_mode
        and calibration.groups is None
        and not is_derandomized
        and val_inliers.size > 0
    ):
        inlier_ref = np.concatenate((calib_scores_ref, val_inliers))
    else:
        inlier_ref = val_inliers

    score_metrics = compute_score_tail_metrics(
        inlier_ref, val_anomalies, calib_scores_ref, tail_fpr=tail_fpr
    )
    if is_derandomized:
        split_max = np.max(calibration.scores, axis=1, keepdims=True)
        anom_split_scores = model_scores[:, y_bool]
        score_metrics["fraction_above_calib_max"] = float(
            np.mean(anom_split_scores > split_max)
        )
        score_metrics["fraction_at_calib_max"] = float(
            np.mean(anom_split_scores == split_max)
        )
        score_metrics["calib_max_tie_count"] = int(
            np.max(np.count_nonzero(calibration.scores == split_max, axis=1))
        )

    alternatives: list[AlternativeOutcome] = []
    if is_derandomized:
        first_p = calculate_p_val(
            model_scores[0], calibration.scores[0], tie_break=TieBreakMode.CLASSICAL
        )
        bh_mask = false_discovery_control(first_p, method="bh") <= alpha_val
        alternatives.append(
            AlternativeOutcome(
                name="single_split_bh",
                power=statistical_power(y_bool, bh_mask),
                fdp=false_discovery_rate(y_bool, bh_mask),
                n_selected=int(np.sum(bh_mask)),
                guarantee=(
                    "Marginal finite-sample FDR <= alpha on one split "
                    "(higher split-to-split variance than e-BH)"
                ),
            )
        )
    elif detector._is_weighted_mode and weights_pair is not None:
        w_cal, w_test = weights_pair
        assert current_p_values is not None
        include_self = not isinstance(detector.estimation, Probabilistic)
        for mode in (Pruning.DETERMINISTIC, Pruning.HOMOGENEOUS, Pruning.HETEROGENEOUS):
            if mode is pruning:
                continue
            p_alt, fdp_alt, sel_alt = evaluate_wcs_pruning(
                current_p_values,
                test_scores,
                calib_scores_ref,
                w_test,
                w_cal,
                y_bool,
                alpha=alpha_val,
                pruning=mode,
                seed=effective_seed,
                kde_support=kde_support,
                include_self_weight=include_self,
            )
            alternatives.append(
                AlternativeOutcome(
                    name=f"wcs_{mode.name.lower()}",
                    power=p_alt,
                    fdp=fdp_alt,
                    n_selected=sel_alt,
                    guarantee=(
                        f"Same WCS FDR assumptions with {mode.name.lower()} pruning"
                    ),
                )
            )
        if (
            isinstance(detector.estimation, Empirical)
            and detector.estimation._tie_break is TieBreakMode.CLASSICAL
        ):
            p_alt, fdp_alt, sel_alt = evaluate_weighted_randomized_wcs(
                test_scores,
                calib_scores_ref,
                w_test,
                w_cal,
                y_bool,
                alpha=alpha_val,
                pruning=Pruning.HOMOGENEOUS,
                seed=effective_seed,
            )
            alternatives.append(
                AlternativeOutcome(
                    name="randomized_wcs_homogeneous",
                    power=p_alt,
                    fdp=fdp_alt,
                    n_selected=sel_alt,
                    guarantee=(
                        "Finite-sample WCS FDR under oracle weights; breaks "
                        "discrete floor using auxiliary randomness"
                    ),
                )
            )
        unweighted_p = calculate_p_val(
            test_scores, calib_scores_ref, tie_break=TieBreakMode.CLASSICAL
        )
        unweighted_mask = (
            false_discovery_control(unweighted_p, method="bh") <= alpha_val
        )
        alternatives.append(
            AlternativeOutcome(
                name="unweighted_bh_reference",
                power=statistical_power(y_bool, unweighted_mask),
                fdp=false_discovery_rate(y_bool, unweighted_mask),
                n_selected=int(np.sum(unweighted_mask)),
                guarantee=(
                    "Reference only: NO target-Q FDR guarantee under "
                    "covariate shift (isolates weighting/pruning cost)"
                ),
            )
        )
    elif calibration.groups is not None:
        pooled_p = calculate_p_val(
            test_scores, calib_scores_ref, tie_break=TieBreakMode.CLASSICAL
        )
        pooled_mask = false_discovery_control(pooled_p, method="bh") <= alpha_val
        alternatives.append(
            AlternativeOutcome(
                name="pooled_bh_reference",
                power=statistical_power(y_bool, pooled_mask),
                fdp=false_discovery_rate(y_bool, pooled_mask),
                n_selected=int(np.sum(pooled_mask)),
                guarantee=(
                    "Reference only: NO per-group guarantee (isolates cost of "
                    "smaller per-group calibration sizes)"
                ),
            )
        )
    else:
        classical_p = calculate_p_val(
            test_scores, calib_scores_ref, tie_break=TieBreakMode.CLASSICAL
        )
        is_conditional = isinstance(detector.estimation, ConditionalEmpirical)
        if is_conditional:
            marg_mask = false_discovery_control(classical_p, method="bh") <= alpha_val
            alternatives.append(
                AlternativeOutcome(
                    name="marginal_bh",
                    power=statistical_power(y_bool, marg_mask),
                    fdp=false_discovery_rate(y_bool, marg_mask),
                    n_selected=int(np.sum(marg_mask)),
                    guarantee=(
                        "Marginal finite-sample FDR <= alpha (weaker than "
                        "calibration-conditional cFDR; isolates adjustment cost)"
                    ),
                )
            )
        elif (
            isinstance(detector.estimation, Empirical)
            and detector.estimation._tie_break is TieBreakMode.RANDOMIZED
        ):
            cls_mask = false_discovery_control(classical_p, method="bh") <= alpha_val
            alternatives.append(
                AlternativeOutcome(
                    name="classical_bh",
                    power=statistical_power(y_bool, cls_mask),
                    fdp=false_discovery_rate(y_bool, cls_mask),
                    n_selected=int(np.sum(cls_mask)),
                    guarantee=(
                        "Deterministic marginal finite-sample FDR <= alpha "
                        "(no auxiliary randomness)"
                    ),
                )
            )
        elif isinstance(detector.estimation, Probabilistic):
            cls_mask = false_discovery_control(classical_p, method="bh") <= alpha_val
            alternatives.append(
                AlternativeOutcome(
                    name="classical_bh",
                    power=statistical_power(y_bool, cls_mask),
                    fdp=false_discovery_rate(y_bool, cls_mask),
                    n_selected=int(np.sum(cls_mask)),
                    guarantee=(
                        "Marginal finite-sample FDR <= alpha (replaces KDE "
                        "heuristic with exact conformal ranks)"
                    ),
                )
            )

        if (
            isinstance(detector.estimation, Empirical)
            and detector.estimation._tie_break is TieBreakMode.CLASSICAL
        ):
            assert current_p_values is not None
            if normalized_method == "bh":
                storey_mask = (
                    adjusted_p_values(
                        current_p_values,
                        method="storey",
                        n_calibration=calib_scores_ref.size,
                    )
                    <= alpha_val
                )
                alternatives.append(
                    AlternativeOutcome(
                        name="conditional_storey_bh" if is_conditional else "storey_bh",
                        power=statistical_power(y_bool, storey_mask),
                        fdp=false_discovery_rate(y_bool, storey_mask),
                        n_selected=int(np.sum(storey_mask)),
                        guarantee=(
                            "Calibration-conditional adaptive Storey-BH FDR <= alpha"
                            if is_conditional
                            else "Finite-sample adaptive FDR <= alpha under "
                            "classical empirical p-values"
                        ),
                    )
                )
            else:
                bh_mask = (
                    false_discovery_control(current_p_values, method="bh") <= alpha_val
                )
                alternatives.append(
                    AlternativeOutcome(
                        name="conditional_bh" if is_conditional else "marginal_bh",
                        power=statistical_power(y_bool, bh_mask),
                        fdp=false_discovery_rate(y_bool, bh_mask),
                        n_selected=int(np.sum(bh_mask)),
                        guarantee=(
                            "Calibration-conditional FDR <= alpha "
                            "(without Storey adaptation)"
                            if is_conditional
                            else "Marginal finite-sample FDR <= alpha"
                        ),
                    )
                )

            if not is_conditional:
                p_rand, fdp_rand, sel_rand = evaluate_randomized_bh(
                    test_scores,
                    calib_scores_ref,
                    y_bool,
                    alpha=alpha_val,
                    seed=effective_seed,
                )
                alternatives.append(
                    AlternativeOutcome(
                        name="randomized_bh",
                        power=p_rand,
                        fdp=fdp_rand,
                        n_selected=sel_rand,
                        guarantee=(
                            "Marginal finite-sample FDR <= alpha; breaks ties "
                            "and floor using auxiliary randomness"
                        ),
                    )
                )

        if is_split:
            cert = FPRCertificate.from_scores(calib_scores_ref, confidence=fpr_conf)
            fpr_mask = cert.select(test_scores, target_fpr=alpha_val)
            alternatives.append(
                AlternativeOutcome(
                    name="fpr_certificate",
                    power=statistical_power(y_bool, fpr_mask),
                    fdp=false_discovery_rate(y_bool, fpr_mask),
                    n_selected=int(np.sum(fpr_mask)),
                    guarantee=(
                        f"{round(100 * fpr_conf)}%-confidence future-inlier "
                        f"FPR <= {alpha_val:g} (not batch FDR)"
                    ),
                )
            )

    if not is_split and not is_derandomized:
        # Resampled strategies reuse calibration scores across folds; the
        # repository documents them as having no finite-sample FDR guarantee,
        # and switching the selection procedure does not restore one.
        strategy_name = type(detector.strategy).__name__
        alternatives = [
            replace(
                alt,
                guarantee=(
                    f"Reference only under {strategy_name}: no finite-sample "
                    "guarantee (resampled calibration). Under Split: "
                    f"{alt.guarantee}"
                ),
            )
            if not alt.guarantee.startswith("Reference only")
            else alt
            for alt in alternatives
        ]

    bottleneck, recommendations = _attribute_bottleneck(
        setup=setup,
        realized_power=realized_power,
        target_power=target_power_val,
        auroc=score_metrics["auroc"],
        tail_recall=score_metrics["tail_recall"],
        tail_fpr=tail_fpr,
        fraction_above_calib_max=score_metrics["fraction_above_calib_max"],
        fraction_at_calib_max=score_metrics["fraction_at_calib_max"],
        calib_max_tie_count=score_metrics["calib_max_tie_count"],
        alternatives=tuple(alternatives),
        is_weighted=detector._is_weighted_mode,
        pruning=pruning,
    )

    return BottleneckDiagnostics(
        setup=setup,
        bottleneck=bottleneck,
        target_power=target_power_val,
        realized_power=realized_power,
        realized_fdp=realized_fdp,
        n_selected=n_selected,
        auroc=score_metrics["auroc"],
        tail_recall=score_metrics["tail_recall"],
        tail_fpr=tail_fpr,
        fraction_above_calib_max=score_metrics["fraction_above_calib_max"],
        fraction_at_calib_max=score_metrics["fraction_at_calib_max"],
        calib_max_tie_count=score_metrics["calib_max_tie_count"],
        alternatives=tuple(alternatives),
        recommendations=tuple(recommendations),
    )


def _attribute_bottleneck(
    *,
    setup: SetupDiagnostics,
    realized_power: float,
    target_power: float,
    auroc: float | None,
    tail_recall: float | None,
    tail_fpr: float,
    fraction_above_calib_max: float,
    fraction_at_calib_max: float,
    calib_max_tie_count: int,
    alternatives: tuple[AlternativeOutcome, ...],
    is_weighted: bool,
    pruning: Pruning,
) -> tuple[BottleneckKind, list[str]]:
    recs: list[str] = []

    if auroc is not None and auroc < _POLARITY_AUROC_THRESHOLD:
        recs.append(
            f"Validation AUROC is {auroc:.3f} (< 0.5): anomalies score lower "
            "than inliers. Verify score_polarity ('higher_is_normal' vs "
            "'higher_is_anomalous')."
        )
        return "polarity", recs

    if realized_power >= target_power:
        recs.append(
            f"Current configuration meets target_power={target_power:.2f} "
            f"(realized power={realized_power:.3f})."
        )
        return "none", recs

    setup_capped = (setup.any_rank_feasible is False) or (
        setup.power_ceiling is not None and setup.power_ceiling < target_power
    )
    scoring_weak = tail_recall is not None and tail_recall < target_power

    if setup_capped and scoring_weak:
        bottleneck: BottleneckKind = "mixed"
    elif setup_capped:
        bottleneck = "setup"
    elif scoring_weak:
        bottleneck = "scoring"
    else:
        bottleneck = "calibration_or_procedure"

    if setup_capped:
        ceiling_detail = (
            f"perfect-separation power ceiling is {setup.power_ceiling:.3f}"
            if setup.power_ceiling is not None
            else f"minimum feasible rank k_min={setup.k_min} exceeds batch size "
            f"{setup.n_test}"
        )
        min_n_hint = (
            f" Increase n_calib to at least {setup.min_calibration_size} "
            "(for delta_bh <= 1),"
            if setup.min_calibration_size is not None
            else " Increase n_calib,"
        )
        recs.append(
            f"Setup bottleneck: {ceiling_detail}, below target_power="
            f"{target_power:.2f}. No detector can overcome this cap."
            f"{min_n_hint} use smaller test batches, relax alpha, or consider "
            "detector.fpr_bounds() if a per-inlier false-alarm threshold fits "
            "your goal."
        )

    if scoring_weak and tail_recall is not None:
        auroc_contrast = (
            f" Despite AUROC={auroc:.3f}, power is governed by extreme-tail "
            "separation, not global ranking."
            if auroc is not None and auroc >= _HIGH_AUROC_CONTRAST_THRESHOLD
            else ""
        )
        recs.append(
            f"Scoring bottleneck: anomaly recall at FPR={tail_fpr:.4g} is "
            f"{tail_recall:.3f} (< {target_power:.2f}).{auroc_contrast} "
            "Additional calibration data alone is unlikely to recover power; "
            "improve the detector or features."
        )

    if (
        calib_max_tie_count > 1
        and fraction_at_calib_max > 0.0
        and fraction_above_calib_max < target_power
    ):
        recs.append(
            f"Score-ceiling ties: {calib_max_tie_count} calibration points tie "
            "at the maximum score, preventing tied anomalies from reaching "
            "1/(n+1). Consider a continuous-valued detector or "
            "Empirical(tie_break='randomized')."
        )

    if is_weighted and pruning is Pruning.DETERMINISTIC:
        hom = next((a for a in alternatives if a.name == "wcs_homogeneous"), None)
        if hom is not None and hom.power > realized_power + 0.05:
            recs.append(
                f"WCS pruning cost: Pruning.HOMOGENEOUS achieved power "
                f"{hom.power:.3f} vs {realized_power:.3f} for "
                "Pruning.DETERMINISTIC on the same weighted scores."
            )

    if setup.regime.startswith("conditional_"):
        marg = next((a for a in alternatives if a.name == "marginal_bh"), None)
        if marg is not None and marg.power > realized_power + 0.05:
            recs.append(
                f"Conditional-validity cost: marginal BH achieved power "
                f"{marg.power:.3f} vs {realized_power:.3f} on the same scores. "
                "Either increase n_calib or switch to marginal Empirical() if "
                "marginal FDR control suffices."
            )

    if not recs and setup.power_ceiling is not None:
        recs.append(
            "Both the setup ceiling and score tail recall support the target, "
            "suggesting calibration-sample variability or procedure-level "
            "conservatism; compare alternatives and inspect stability across "
            "calibration splits."
        )
    elif not recs:
        marker_note = (
            " (weighted n_eff and self-atom markers are descriptive, not a "
            "rejection boundary)"
            if is_weighted
            else ""
        )
        recs.append(
            "Score tail recall supports the target, but no exact setup power "
            f"ceiling is available for this regime{marker_note}, so a "
            "calibration-size limit is not ruled out. Compare alternatives, "
            "try a larger calibration set or smaller batches, and inspect "
            "stability across calibration splits."
        )

    return bottleneck, recs


__all__ = [
    "AlternativeOutcome",
    "BottleneckDiagnostics",
    "SetupDiagnostics",
    "diagnose_bottleneck",
    "diagnose_setup",
    "min_calibration_size",
    "power_ceiling",
]
