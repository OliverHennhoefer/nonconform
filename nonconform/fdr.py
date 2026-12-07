"""Public false-discovery and false-alarm procedures for anomaly evidence."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from nonconform.structures import ConformalResult

from ._internal import Pruning, ScorePolarity
from ._internal import certificates as _certificates
from ._internal import e_values as _e_value_core
from ._internal import fdp_bounds as _fdp_bounds
from ._internal import fpr_bounds as _fpr_bounds
from ._internal import validation as _validation
from ._internal import wcs as _wcs
from ._internal.validation import validate_probability


@dataclass(slots=True, frozen=True)
class EValueSelectionResult:
    """Batch e-value FDR selection result.

    Attributes:
        e_values: Uniformly aggregated conformal e-values.
        selected: Boolean e-BH discovery mask.
        alpha: Target FDR level supplied to e-BH.
        alpha_bh: Fixed inner threshold used to construct split e-values.
        e_threshold: Selected e-value cutoff, or infinity when none are selected.
        n_repetitions: Number of split-conformal results aggregated.
        n_calibration: Number of calibration scores in every repetition.
        tie_seed: Seed used for randomized score ties, or None when ties were
            rejected.
    """

    e_values: np.ndarray
    selected: np.ndarray
    alpha: float
    alpha_bh: float
    e_threshold: float
    n_repetitions: int
    n_calibration: int
    tie_seed: int | None

    def __post_init__(self) -> None:
        """Copy array fields and expose them as read-only snapshots."""
        e_values = np.asarray(self.e_values, dtype=float).copy()
        selected = np.asarray(self.selected, dtype=bool).copy()
        e_values.flags.writeable = False
        selected.flags.writeable = False
        object.__setattr__(self, "e_values", e_values)
        object.__setattr__(self, "selected", selected)


@dataclass(slots=True, init=False, eq=False)
class FDPCertificate:
    """Immutable simultaneous certificate for realized FDP at p-value cutoffs.

    Construct via ``detector.fdp_bounds(x)``, ``result.fdp_bounds()``, or the
    expert ``from_p_values()`` factory. Choose the envelope method before
    inspecting its curve. Thresholds may then be explored within this fixed
    testing family. Confidence is simultaneous coverage, not an FDR target.
    Monte Carlo coverage is joint over the data and independent envelope
    sampling, not conditional on every fixed seed or realized envelope. Choose
    settings before inspecting bounds; do not cherry-pick seeds or repeated
    constructions. The deterministic ``ks`` method has no sampling randomness.

    Evidence and default-grid diagnostics are read-only arrays. Queries never
    resample. ``select(t)`` returns an original-order NumPy mask for p <= t;
    t is a p-value cutoff, not a requested FDP bound.
    """

    _p_values: np.ndarray = field(repr=False)
    _support: np.ndarray = field(repr=False)
    _counts: np.ndarray = field(repr=False)
    _prefix_minima: np.ndarray | None = field(repr=False)
    _envelope: _fdp_bounds.Envelope = field(repr=False)

    def __init__(self) -> None:
        """Require validated construction through the certificate factories."""
        raise TypeError(
            "Use detector.fdp_bounds(), result.fdp_bounds(), or "
            "FDPCertificate.from_p_values()."
        )

    def __setattr__(self, name: str, value: object) -> None:
        """Prevent mutation after validated factory construction."""
        raise AttributeError("FDPCertificate is immutable.")

    def __delattr__(self, name: str) -> None:
        """Prevent deletion of certificate state."""
        raise AttributeError("FDPCertificate is immutable.")

    def __repr__(self) -> str:
        """Summarize configuration without dumping evidence arrays."""
        return (
            f"FDPCertificate(method={self.method!r}, confidence={self.confidence}, "
            f"n_test={self.n_test}, n_calibration={self.n_calibration}, "
            f"boost={self.boost})"
        )

    def __reduce__(
        self,
    ) -> tuple[
        Callable[
            [
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
                _fdp_bounds.Envelope,
            ],
            FDPCertificate,
        ],
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            _fdp_bounds.Envelope,
        ],
    ]:
        """Rebuild immutable evidence while retaining the prepared envelope."""
        return self._from_state, (
            self._p_values,
            self._support,
            self._counts,
            self._prefix_minima,
            self._envelope,
        )

    @classmethod
    def _from_state(
        cls,
        p_values: np.ndarray,
        support: np.ndarray,
        counts: np.ndarray,
        prefix_minima: np.ndarray | None,
        envelope: _fdp_bounds.Envelope,
    ) -> FDPCertificate:
        """Construct an immutable certificate from prepared internal state."""
        certificate = object.__new__(cls)
        object.__setattr__(
            certificate, "_p_values", _certificates.immutable_array(p_values)
        )
        object.__setattr__(
            certificate, "_support", _certificates.immutable_array(support)
        )
        object.__setattr__(
            certificate, "_counts", _certificates.immutable_array(counts)
        )
        object.__setattr__(
            certificate,
            "_prefix_minima",
            None
            if prefix_minima is None
            else _certificates.immutable_array(prefix_minima),
        )
        object.__setattr__(certificate, "_envelope", envelope)
        return certificate

    @classmethod
    def from_p_values(
        cls,
        p_values: np.ndarray,
        *,
        n_calibration: int,
        confidence: float = 0.95,
        method: str = "mc_thc",
        n_resamples: int | None = None,
        seed: int | None = None,
        boost: bool = True,
        lower: float | None = None,
        upper: float | None = None,
        beta: float | None = None,
    ) -> FDPCertificate:
        """Certify external p-values; the caller owns provenance assumptions.

        Requires unweighted empirical split-conformal p-values from a fixed
        scoring map and the reference method's exchangeability assumptions.
        Native detector/snapshot entry points check supported scope; this expert
        route cannot. Scientific exchangeability is never established by code.

        Args:
            p_values: Nonempty 1D testing family in [0, 1], in original order.
            n_calibration: Positive calibration size shared by all p-values.
            confidence: Simultaneous coverage probability in (0, 1), jointly
                over data and independent sampling for Monte Carlo methods.
            method: mc_thc (default), mc_hc, mc_ks, ks, or mc_bj.
            n_resamples: Monte Carlo draws; defaults to 1000 for MC methods.
            seed: Monte Carlo seed only. None draws fresh randomness once.
            boost: Apply threshold-specific sharpening (default True).
            lower: THC lower truncation, default 0.01.
            upper: THC upper truncation, default 0.99.
            beta: THC exponent in (0, 1], default 0.5.

        Method-specific options must be omitted or None when inapplicable.
        Deterministic ks accepts neither n_resamples nor seed. A fixed Monte
        Carlo seed gives reproducibility, not a separate conditional coverage
        guarantee. Choose all settings before inspecting the curve; do not
        cherry-pick seeds or reconstruct certificates to improve their bounds.
        Berk-Jones inversion uses a conservative internal numerical tolerance.

        References:
            Song, Jin, and Candès, "Everywhere Valid Bounds on False Discovery
            Proportions in Conformal Inference" (2026), arXiv:2605.20726.
        """
        values = _fdp_bounds.as_p_values("p_values", p_values)
        envelope = _fdp_bounds.prepare_envelope(
            n_calibration=n_calibration,
            n_test=values.size,
            confidence=confidence,
            method=method,
            n_resamples=n_resamples,
            seed=seed,
            boost=boost,
            lower=lower,
            upper=upper,
            beta=beta,
        )
        support, counts = np.unique(values, return_counts=True)
        counts = np.cumsum(counts)
        minima = None
        if boost:
            minima = np.minimum.accumulate(
                np.minimum(
                    values.size, values.size * envelope.evaluate(support) - counts
                )
            )
        return cls._from_state(values, support, counts, minima, envelope)

    def _query(self, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return counts and bounds using prepared inclusive support ranks."""
        positions = np.searchsorted(self._support, thresholds, side="right") - 1
        safe_positions = np.maximum(positions, 0)
        counts = np.where(positions >= 0, self._counts[safe_positions], 0)
        if self._prefix_minima is not None:
            numerator = np.where(
                positions >= 0, self._prefix_minima[safe_positions] + counts, 0.0
            )
        else:
            numerator = self.n_test * self._envelope.evaluate(thresholds)
        bounds = np.divide(
            numerator,
            counts,
            out=np.zeros_like(numerator, dtype=float),
            where=counts > 0,
        )
        return counts, np.clip(bounds, 0.0, 1.0)

    def bound_at(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the simultaneous FDP bound at scalar or vector cutoffs."""
        thresholds, scalar = _fdp_bounds.as_threshold_query(threshold)
        _, bounds = self._query(thresholds)
        return float(bounds[0]) if scalar else bounds

    def precision_at(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return 1 - bound_at(threshold), a simultaneous precision lower bound."""
        return 1.0 - self.bound_at(threshold)

    def select(self, threshold: float) -> np.ndarray:
        """Return an original-order Boolean NumPy mask for p <= threshold."""
        thresholds, scalar = _fdp_bounds.as_threshold_query(threshold)
        if not scalar:
            raise ValueError("threshold must be a scalar for select().")
        return self._p_values <= thresholds[0]

    def to_frame(self, thresholds: np.ndarray | None = None) -> pd.DataFrame:
        """Report a grid; default to sorted unique observed p-values.

        Explicit grids preserve order and duplicates and may be empty.
        Returned tables are independent of the certificate.
        """
        grid = (
            self._support
            if thresholds is None
            else _fdp_bounds.as_thresholds(thresholds)
        )
        counts, bounds = self._query(grid)
        return pd.DataFrame(
            {
                "threshold": grid.copy(),
                "discoveries": counts,
                "fdp_upper_bound": bounds,
                "precision_lower_bound": 1.0 - bounds,
            }
        )

    @property
    def p_values(self) -> np.ndarray:
        """Read-only evidence in original observation order."""
        return _certificates.immutable_array(self._p_values)

    @property
    def thresholds(self) -> np.ndarray:
        """Read-only default grid of sorted unique observed p-values."""
        return _certificates.immutable_array(self._support)

    @property
    def rejection_counts(self) -> np.ndarray:
        """Read-only discovery counts on the default grid."""
        return _certificates.immutable_array(self._counts)

    @property
    def fdp_upper_bounds(self) -> np.ndarray:
        """Read-only FDP upper bounds on the default grid."""
        return _certificates.immutable_array(self.bound_at(self._support))

    @property
    def precision_lower_bounds(self) -> np.ndarray:
        """Read-only precision lower bounds on the default grid."""
        return _certificates.immutable_array(self.precision_at(self._support))

    @property
    def n_calibration(self) -> int:
        """Calibration sample size."""
        return self._envelope.n_calibration

    @property
    def n_test(self) -> int:
        """Fixed testing-family size."""
        return self._envelope.n_test

    @property
    def confidence(self) -> float:
        """Coverage level, joint over data and sampling for Monte Carlo methods."""
        return self._envelope.confidence

    @property
    def method(self) -> str:
        """Normalized envelope method."""
        return self._envelope.method

    @property
    def n_resamples(self) -> int | None:
        """Effective Monte Carlo draws; None for deterministic KS."""
        return self._envelope.n_resamples

    @property
    def seed(self) -> int | None:
        """Monte Carlo seed supplied at construction, or None."""
        return self._envelope.seed

    @property
    def boost(self) -> bool:
        """Whether threshold-specific sharpening is enabled."""
        return self._envelope.boost

    @property
    def lower(self) -> float | None:
        """Effective THC lower truncation; otherwise None."""
        return self._envelope.lower

    @property
    def upper(self) -> float | None:
        """Effective THC upper truncation; otherwise None."""
        return self._envelope.upper

    @property
    def beta(self) -> float | None:
        """Effective THC exponent; otherwise None."""
        return self._envelope.beta


@dataclass(slots=True, init=False, eq=False)
class FPRCertificate:
    """Immutable simultaneous certificate for raw-score false-positive rates.

    Construct via ``detector.fpr_bounds()``, ``result.fpr_bounds()``, or the
    expert ``from_scores()`` factory. Calibration scores must be finite and use
    the anomalous-higher convention. The certificate's uniform upper band can
    be queried at arbitrary score thresholds and inverted to choose a threshold
    for a target false-positive rate.

    Coverage requires clean calibration and future inlier scores that are
    i.i.d. conditional on a scoring map fixed independently of calibration.
    Exchangeability alone is insufficient.

    With probability at least ``confidence`` over the calibration draw,
    conditional on the independently fitted scoring map, the upper band covers
    the population inlier false-alarm rate simultaneously at every threshold.
    On that event, a threshold selected for ``target_fpr`` has future-inlier
    false-alarm probability at most that target. The deterministic finite-sample
    one-sided KS band is prepared once and reused by all threshold queries.
    Copying and pickle roundtrips preserve this band and immutable evidence.
    """

    _calibration_scores: np.ndarray = field(repr=False)
    _thresholds: np.ndarray = field(repr=False)
    _alarm_counts: np.ndarray = field(repr=False)
    _band: _fpr_bounds.KSBand = field(repr=False)

    def __init__(self) -> None:
        """Require validated construction through the certificate factories."""
        raise TypeError(
            "Use detector.fpr_bounds(), result.fpr_bounds(), or "
            "FPRCertificate.from_scores()."
        )

    def __setattr__(self, name: str, value: object) -> None:
        """Prevent mutation after validated factory construction."""
        raise AttributeError("FPRCertificate is immutable.")

    def __delattr__(self, name: str) -> None:
        """Prevent deletion of certificate state."""
        raise AttributeError("FPRCertificate is immutable.")

    def __repr__(self) -> str:
        """Summarize configuration without dumping calibration scores."""
        return (
            f"FPRCertificate(method={self.method!r}, "
            f"confidence={self.confidence}, "
            f"n_calibration={self.n_calibration})"
        )

    def __reduce__(
        self,
    ) -> tuple[
        Callable[[np.ndarray, _fpr_bounds.KSBand], FPRCertificate],
        tuple[np.ndarray, _fpr_bounds.KSBand],
    ]:
        """Rebuild immutable evidence while retaining the prepared KS band."""
        return self._from_calibration, (self._calibration_scores, self._band)

    @classmethod
    def from_scores(
        cls,
        calibration_scores: np.ndarray,
        *,
        confidence: float = 0.95,
    ) -> FPRCertificate:
        """Certify an external anomalous-higher calibration-score sample.

        This expert route trusts the caller to provide clean calibration scores
        that are i.i.d. from the deployment inlier distribution, conditional on
        a scoring map fixed independently of calibration. Future inlier scores
        must be independent draws from that same distribution. Exchangeability
        alone is insufficient. It constructs a deterministic finite-sample
        one-sided KS band for the false-positive rate of every raw-score
        threshold. Confidence is simultaneous coverage over the calibration
        draw, conditional on the independently fitted scoring map.

        Args:
            calibration_scores: Nonempty, finite, one-dimensional scores for
                calibration observations known to represent inliers.
            confidence: Simultaneous coverage probability in ``(0, 1)``.

        Returns:
            An immutable raw-score FPR certificate.

        Raises:
            RuntimeError: If the numerical KS cutoff is not finite or lies
                outside ``[0, 1]``.

        Note:
            The score convention is anomalous-higher. Native detector entry
            points normalize detector polarity before constructing the
            certificate; external callers must do so themselves.
        """
        scores = _fpr_bounds.as_calibration_scores(
            "calibration_scores", calibration_scores
        )
        band = _fpr_bounds.prepare_ks_band(
            n_calibration=scores.size,
            confidence=confidence,
        )
        return cls._from_calibration(scores, band)

    @classmethod
    def _from_calibration(
        cls, scores: np.ndarray, band: _fpr_bounds.KSBand
    ) -> FPRCertificate:
        """Own validated evidence and derive its complete decision grid."""
        sorted_scores = np.sort(scores)
        with np.errstate(over="ignore"):
            thresholds = np.unique(
                np.r_[-np.inf, np.nextafter(sorted_scores, np.inf), np.inf]
            )
        alarm_counts = scores.size - np.searchsorted(
            sorted_scores, thresholds, side="left"
        )

        certificate = object.__new__(cls)
        object.__setattr__(
            certificate,
            "_calibration_scores",
            _certificates.immutable_array(scores),
        )
        object.__setattr__(
            certificate,
            "_thresholds",
            _certificates.immutable_array(thresholds),
        )
        object.__setattr__(
            certificate,
            "_alarm_counts",
            _certificates.immutable_array(alarm_counts),
        )
        object.__setattr__(certificate, "_band", band)
        return certificate

    def _query(self, thresholds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return inclusive calibration tail counts and upper bounds."""
        positions = np.searchsorted(self._thresholds, thresholds, side="right") - 1
        counts = self._alarm_counts[positions]
        bounds = _fpr_bounds.upper_bound(
            counts,
            thresholds=thresholds,
            n_calibration=self.n_calibration,
            critical_value=self.critical_value,
        )
        return counts, bounds

    def bound_at(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the simultaneous FPR upper bound at score thresholds."""
        thresholds, scalar = _fpr_bounds.as_threshold_query(threshold)
        _, bounds = self._query(thresholds)
        return float(bounds[0]) if scalar else bounds

    def threshold_for(self, target_fpr: float) -> np.float64:
        """Return the least-conservative threshold certified for ``target_fpr``.

        The returned threshold uses the inclusive ``score >= threshold`` rule.
        It is a ``numpy.float64`` scalar to preserve precision when comparing
        with lower-precision NumPy scores. Keep this scalar dtype for direct
        comparisons, or use ``select()``.
        If no finite threshold supported by the calibration scores can satisfy
        the target, ``numpy.inf`` is returned; applying it to finite scores
        produces an empty selection with certified FPR zero.
        """
        target = _fpr_bounds.validate_target_fpr(target_fpr)
        _, bounds = self._query(self._thresholds)
        return self._thresholds[np.flatnonzero(bounds <= target)[0]]

    def select(
        self,
        scores: np.ndarray,
        *,
        threshold: float | None = None,
        target_fpr: float | None = None,
    ) -> np.ndarray:
        """Return an original-order mask for an explicit or certified threshold.

        Exactly one of ``threshold`` or ``target_fpr`` must be supplied. Scores
        must use the anomalous-higher convention and are classified with the
        inclusive rule ``score >= threshold``.
        """
        if (threshold is None) == (target_fpr is None):
            raise ValueError("Supply exactly one of threshold or target_fpr.")
        if target_fpr is not None:
            threshold_value = self.threshold_for(target_fpr)
        else:
            thresholds, scalar = _fpr_bounds.as_threshold_query(threshold)
            if not scalar:
                raise ValueError("threshold must be a scalar for select().")
            threshold_value = float(thresholds[0])
        return _fpr_bounds.as_scores("scores", scores) >= threshold_value

    def to_frame(self, thresholds: np.ndarray | None = None) -> pd.DataFrame:
        """Report empirical and certified FPR on a threshold grid.

        The default grid starts at ``-inf``, steps just above each unique
        calibration score, and ends at ``inf`` for the empty rule. It includes
        every threshold considered by ``threshold_for()``.
        Explicit grids preserve their order and duplicates.
        """
        if thresholds is None:
            grid = self._thresholds
        else:
            grid, scalar = _fpr_bounds.as_threshold_query(thresholds)
            if scalar:
                raise ValueError("thresholds must be a 1D array.")
        counts, bounds = self._query(grid)
        return pd.DataFrame(
            {
                "threshold": grid.copy(),
                "alarm_counts": counts,
                "empirical_fpr": counts / self.n_calibration,
                "fpr_upper_bound": bounds,
            }
        )

    def export_threshold(
        self,
        *,
        target_fpr: float | None = None,
        threshold: float | None = None,
        score_polarity: ScorePolarity
        | Literal["higher_is_anomalous", "higher_is_normal"] = "higher_is_anomalous",
        metadata: Mapping[str, Any] | None = None,
    ) -> CertifiedThreshold:
        """Export a single certified threshold rule as a portable JSON artifact.

        Produces an immutable :class:`CertifiedThreshold` containing the exact
        IEEE-754 ``float64`` cutoff, raw-score polarity and comparison operator
        (``">="`` for ``"higher_is_anomalous"`` or ``"<="`` for
        ``"higher_is_normal"``), simultaneous FPR upper bound, empirical
        calibration FPR, confidence, calibration size, and optional JSON-safe
        audit metadata.

        Exactly one of ``target_fpr`` or ``threshold`` must be supplied.
        ``threshold`` is interpreted in this certificate's internal
        anomalous-higher space (matching :meth:`bound_at` and :meth:`select`).
        Pass ``score_polarity="higher_is_normal"`` (for example
        ``detector.score_polarity`` for scikit-learn normality scorers) to
        convert the exported rule so it can be applied directly to raw scorer
        outputs without negating scores at inference time.

        Args:
            target_fpr: Desired operational false-positive-rate cap in
                ``(0, 1)``. Mutually exclusive with ``threshold``.
            threshold: Explicit threshold in anomalous-higher space (may be
                finite or ``±inf``). Mutually exclusive with ``target_fpr``.
            score_polarity: Raw-score direction expected by the downstream
                deployment consumer. Defaults to ``"higher_is_anomalous"``.
            metadata: Optional mapping of strictly JSON-serializable audit
                fields (for example model version or dataset identifier).

        Returns:
            An immutable, RFC 8259 JSON-serializable :class:`CertifiedThreshold`.
        """
        if (threshold is None) == (target_fpr is None):
            raise ValueError("Supply exactly one of threshold or target_fpr.")
        polarity = _fpr_bounds.normalize_export_polarity(score_polarity)
        meta = _fpr_bounds.validate_json_metadata(metadata)
        if target_fpr is not None:
            resolved_target: float | None = _fpr_bounds.validate_target_fpr(target_fpr)
            norm_threshold = np.float64(self.threshold_for(resolved_target))
        else:
            resolved_target = None
            thresholds, scalar = _fpr_bounds.as_threshold_query(threshold)
            if not scalar:
                raise ValueError("threshold must be a scalar for export_threshold().")
            norm_threshold = np.float64(thresholds[0])

        counts, bounds = self._query(np.array([float(norm_threshold)], dtype=float))
        emp_fpr = float(counts[0] / self.n_calibration)
        bound = float(bounds[0])

        if polarity is ScorePolarity.HIGHER_IS_NORMAL:
            raw_threshold = np.float64(-norm_threshold)
            comparison: Literal[">=", "<="] = "<="
        else:
            raw_threshold = np.float64(norm_threshold)
            comparison = ">="

        return CertifiedThreshold._construct(
            schema_version=_fpr_bounds.THRESHOLD_SCHEMA_VERSION,
            method=self.method,
            score_polarity=polarity,
            comparison=comparison,
            threshold=raw_threshold,
            target_fpr=resolved_target,
            certified_fpr_upper_bound=bound,
            empirical_fpr=emp_fpr,
            confidence=self.confidence,
            n_calibration=self.n_calibration,
            critical_value=self.critical_value,
            metadata=meta,
        )

    @property
    def calibration_scores(self) -> np.ndarray:
        """Read-only calibration scores in their original order."""
        return _certificates.immutable_array(self._calibration_scores)

    @property
    def thresholds(self) -> np.ndarray:
        """Read-only complete decision grid, including both infinite endpoints."""
        return _certificates.immutable_array(self._thresholds)

    @property
    def alarm_counts(self) -> np.ndarray:
        """Read-only inclusive calibration alarm counts on the default grid."""
        return _certificates.immutable_array(self._alarm_counts)

    @property
    def empirical_fpr(self) -> np.ndarray:
        """Empirical calibration FPR on the default threshold grid."""
        return _certificates.immutable_array(
            self._alarm_counts.astype(float) / self.n_calibration
        )

    @property
    def fpr_upper_bounds(self) -> np.ndarray:
        """Simultaneous FPR upper bounds on the default threshold grid."""
        return _certificates.immutable_array(self.bound_at(self._thresholds))

    @property
    def critical_value(self) -> float:
        """Prepared finite-sample one-sided KS critical value and band floor."""
        return self._band.critical_value

    @property
    def n_calibration(self) -> int:
        """Calibration sample size."""
        return self._band.n_calibration

    @property
    def confidence(self) -> float:
        """Simultaneous coverage probability over the clean calibration draw."""
        return self._band.confidence

    @property
    def method(self) -> str:
        """The fixed certificate construction method."""
        return "ks"


@dataclass(slots=True, init=False, eq=False)
class CertifiedThreshold:
    """Immutable, portable certified raw-score threshold artifact.

    Construct via :meth:`FPRCertificate.export_threshold` or reload from JSON
    with :meth:`from_dict`, :meth:`from_json`, or :meth:`load`.

    Serializes to strict RFC 8259 JSON (representing ``±inf`` explicitly via
    ``threshold_kind`` and preserving exact IEEE-754 ``float64`` bit patterns
    via ``threshold_hex``) so thresholds certified offline can be audited and
    deployed across Python, Rust, Go, Java, TypeScript, or SQL without losing
    tie-exclusion precision or score polarity.

    When applying the rule in Python, :meth:`select` and :meth:`is_anomalous`
    promote incoming scores to ``float64`` before comparing with
    ``score >= threshold`` (for ``"higher_is_anomalous"``) or
    ``score <= threshold`` (for ``"higher_is_normal"``), preserving exact
    lower-precision (``float16`` / ``float32``) tie exclusion.
    """

    _schema_version: str
    _method: str
    _score_polarity: ScorePolarity
    _comparison: Literal[">=", "<="]
    _threshold: np.float64
    _target_fpr: float | None
    _certified_fpr_upper_bound: float
    _empirical_fpr: float
    _confidence: float
    _n_calibration: int
    _critical_value: float
    _metadata: dict[str, Any]

    def __init__(self) -> None:
        """Require construction via export_threshold() or JSON loaders."""
        raise TypeError(
            "Use FPRCertificate.export_threshold(), CertifiedThreshold.from_dict(), "
            "from_json(), or load()."
        )

    def __setattr__(self, name: str, value: object) -> None:
        """Prevent mutation after validated construction."""
        raise AttributeError("CertifiedThreshold is immutable.")

    def __delattr__(self, name: str) -> None:
        """Prevent deletion of artifact fields."""
        raise AttributeError("CertifiedThreshold is immutable.")

    @classmethod
    def _construct(
        cls,
        *,
        schema_version: str,
        method: str,
        score_polarity: ScorePolarity,
        comparison: Literal[">=", "<="],
        threshold: np.float64,
        target_fpr: float | None,
        certified_fpr_upper_bound: float,
        empirical_fpr: float,
        confidence: float,
        n_calibration: int,
        critical_value: float,
        metadata: dict[str, Any],
    ) -> CertifiedThreshold:
        obj = object.__new__(cls)
        object.__setattr__(obj, "_schema_version", schema_version)
        object.__setattr__(obj, "_method", method)
        object.__setattr__(obj, "_score_polarity", score_polarity)
        object.__setattr__(obj, "_comparison", comparison)
        object.__setattr__(obj, "_threshold", np.float64(threshold))
        object.__setattr__(obj, "_target_fpr", target_fpr)
        object.__setattr__(
            obj, "_certified_fpr_upper_bound", float(certified_fpr_upper_bound)
        )
        object.__setattr__(obj, "_empirical_fpr", float(empirical_fpr))
        object.__setattr__(obj, "_confidence", float(confidence))
        object.__setattr__(obj, "_n_calibration", int(n_calibration))
        object.__setattr__(obj, "_critical_value", float(critical_value))
        object.__setattr__(obj, "_metadata", deepcopy(metadata))
        return obj

    def __eq__(self, other: object) -> bool:
        """Compare all semantic fields, including exact float64 threshold value."""
        if not isinstance(other, CertifiedThreshold):
            return NotImplemented
        return (
            self._schema_version == other._schema_version
            and self._method == other._method
            and self._score_polarity is other._score_polarity
            and self._comparison == other._comparison
            and float(self._threshold) == float(other._threshold)
            and self._target_fpr == other._target_fpr
            and self._certified_fpr_upper_bound == other._certified_fpr_upper_bound
            and self._empirical_fpr == other._empirical_fpr
            and self._confidence == other._confidence
            and self._n_calibration == other._n_calibration
            and self._critical_value == other._critical_value
            and self._metadata == other._metadata
        )

    def __repr__(self) -> str:
        """Return a concise audit summary of the certified threshold."""
        return (
            f"CertifiedThreshold(rule={self.rule_expression()!r}, "
            f"score_polarity={_fpr_bounds.polarity_to_str(self._score_polarity)!r}, "
            f"certified_fpr_upper_bound={self._certified_fpr_upper_bound:.4g}, "
            f"confidence={self._confidence:g}, n_calibration={self._n_calibration})"
        )

    def __reduce__(
        self,
    ) -> tuple[Callable[[dict[str, Any]], CertifiedThreshold], tuple[dict[str, Any]]]:
        """Support pickle and copy.deepcopy via the validated dictionary schema."""
        return self.from_dict, (self.to_dict(),)

    def select(
        self, scores: np.ndarray | pd.Series | Sequence[float]
    ) -> np.ndarray | pd.Series:
        """Apply this certified threshold rule to a batch of raw scores.

        Promotes scores to ``float64`` before applying ``>=`` or ``<=``,
        preserving exact tie exclusion for ``float16`` and ``float32`` inputs.
        Returns a pandas ``Series`` named ``"selected"`` when given a
        ``Series``, otherwise a 1D Boolean NumPy ``ndarray``.
        """
        index = scores.index if isinstance(scores, pd.Series) else None
        arr = _fpr_bounds.as_scores("scores", scores)
        if self._comparison == ">=":
            mask = arr >= self._threshold
        else:
            mask = arr <= self._threshold
        if index is not None:
            return pd.Series(mask, index=index, name="selected")
        return mask

    def is_anomalous(self, score: float) -> bool:
        """Apply this certified threshold rule to a single finite scalar score."""
        val = _fpr_bounds.as_finite_scalar("score", score)
        if self._comparison == ">=":
            return bool(val >= self._threshold)
        return bool(val <= self._threshold)

    def rule_expression(self, score_name: str = "score") -> str:
        """Return a readable comparison expression in the raw score's polarity."""
        val = float(self._threshold)
        if math.isinf(val):
            empty = (self._comparison == ">=" and val > 0.0) or (
                self._comparison == "<=" and val < 0.0
            )
            return "FALSE" if empty else "TRUE"
        return f"{score_name} {self._comparison} {val!r}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize this artifact to a strict RFC 8259 JSON-compatible dict."""
        val, hex_val, kind = _fpr_bounds.encode_threshold_value(self._threshold)
        return {
            "schema_version": self._schema_version,
            "method": self._method,
            "score_polarity": _fpr_bounds.polarity_to_str(self._score_polarity),
            "comparison": self._comparison,
            "threshold": val,
            "threshold_hex": hex_val,
            "threshold_kind": kind,
            "target_fpr": self._target_fpr,
            "certified_fpr_upper_bound": self._certified_fpr_upper_bound,
            "empirical_fpr": self._empirical_fpr,
            "confidence": self._confidence,
            "n_calibration": self._n_calibration,
            "critical_value": self._critical_value,
            "metadata": deepcopy(self._metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CertifiedThreshold:
        """Validate and reconstruct a :class:`CertifiedThreshold` from a dict."""
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping.")
        required = (
            "schema_version",
            "method",
            "score_polarity",
            "comparison",
            "threshold_kind",
            "certified_fpr_upper_bound",
            "empirical_fpr",
            "confidence",
            "n_calibration",
            "critical_value",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ValueError(
                f"CertifiedThreshold payload is missing required keys: "
                f"{', '.join(missing)}."
            )

        schema_version = payload["schema_version"]
        if schema_version != _fpr_bounds.THRESHOLD_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported CertifiedThreshold schema_version {schema_version!r}; "
                f"expected {_fpr_bounds.THRESHOLD_SCHEMA_VERSION!r}."
            )
        method = payload["method"]
        if not isinstance(method, str) or not method.strip():
            raise ValueError("method must be a non-empty string.")
        polarity = _fpr_bounds.normalize_export_polarity(payload["score_polarity"])
        comparison = payload["comparison"]
        expected_comparison: Literal[">=", "<="] = (
            "<=" if polarity is ScorePolarity.HIGHER_IS_NORMAL else ">="
        )
        if comparison != expected_comparison:
            raise ValueError(
                f"comparison {comparison!r} is inconsistent with score_polarity "
                f"{_fpr_bounds.polarity_to_str(polarity)!r} "
                f"(expected {expected_comparison!r})."
            )

        threshold = _fpr_bounds.decode_threshold_value(
            threshold=payload.get("threshold"),
            threshold_hex=payload.get("threshold_hex"),
            threshold_kind=payload["threshold_kind"],
        )
        raw_target = payload.get("target_fpr")
        target_fpr = (
            None if raw_target is None else _fpr_bounds.validate_target_fpr(raw_target)
        )
        bound = _fpr_bounds.validate_unit_interval(
            "certified_fpr_upper_bound", payload["certified_fpr_upper_bound"]
        )
        emp_fpr = _fpr_bounds.validate_unit_interval(
            "empirical_fpr", payload["empirical_fpr"]
        )
        confidence = _validation.validate_probability(
            "confidence", payload["confidence"]
        )
        n_cal = _validation.validate_positive_integer(
            "n_calibration", payload["n_calibration"]
        )
        crit = _fpr_bounds.validate_unit_interval(
            "critical_value", payload["critical_value"]
        )
        meta = _fpr_bounds.validate_json_metadata(payload.get("metadata"))

        return cls._construct(
            schema_version=schema_version,
            method=method,
            score_polarity=polarity,
            comparison=expected_comparison,
            threshold=threshold,
            target_fpr=target_fpr,
            certified_fpr_upper_bound=bound,
            empirical_fpr=emp_fpr,
            confidence=confidence,
            n_calibration=n_cal,
            critical_value=crit,
            metadata=meta,
        )

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize this artifact to a strict RFC 8259 JSON string."""
        return json.dumps(
            self.to_dict(), allow_nan=False, indent=indent, sort_keys=True
        )

    @classmethod
    def from_json(cls, data: str | bytes | bytearray) -> CertifiedThreshold:
        """Deserialize and validate a :class:`CertifiedThreshold` from JSON."""
        try:
            loaded = json.loads(data)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid CertifiedThreshold JSON payload.") from exc
        if not isinstance(loaded, dict):
            raise ValueError("CertifiedThreshold JSON payload must be a JSON object.")
        return cls.from_dict(loaded)

    def save(self, path: str | os.PathLike[str], *, indent: int | None = 2) -> Path:
        """Write this artifact as UTF-8 strict RFC 8259 JSON and return the path."""
        target = Path(path)
        target.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> CertifiedThreshold:
        """Load and validate a :class:`CertifiedThreshold` from a JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    @property
    def schema_version(self) -> str:
        """Portable JSON schema version."""
        return self._schema_version

    @property
    def method(self) -> str:
        """Calibration certificate method (e.g., ``'ks'``)."""
        return self._method

    @property
    def score_polarity(self) -> ScorePolarity:
        """Raw-score direction expected by :meth:`select` and :meth:`is_anomalous`."""
        return self._score_polarity

    @property
    def comparison(self) -> Literal[">=", "<="]:
        """Comparison operator applied to raw scores."""
        return self._comparison

    @property
    def threshold(self) -> np.float64:
        """Exact ``numpy.float64`` threshold in the declared ``score_polarity``."""
        return self._threshold

    @property
    def target_fpr(self) -> float | None:
        """Requested operational FPR target, or ``None`` if exported by threshold."""
        return self._target_fpr

    @property
    def certified_fpr_upper_bound(self) -> float:
        """Simultaneous FPR upper bound certified at this threshold."""
        return self._certified_fpr_upper_bound

    @property
    def empirical_fpr(self) -> float:
        """Empirical calibration tail fraction at this threshold."""
        return self._empirical_fpr

    @property
    def confidence(self) -> float:
        """Simultaneous coverage probability over the calibration draw."""
        return self._confidence

    @property
    def n_calibration(self) -> int:
        """Calibration sample size behind the certificate."""
        return self._n_calibration

    @property
    def critical_value(self) -> float:
        """Prepared finite-sample one-sided KS critical value."""
        return self._critical_value

    @property
    def metadata(self) -> dict[str, Any]:
        """Defensive copy of user-supplied JSON audit metadata."""
        return deepcopy(self._metadata)


def conformal_e_values(
    test_scores: np.ndarray,
    calib_scores: np.ndarray,
    *,
    alpha_bh: float,
    tie_seed: int | None = None,
) -> np.ndarray:
    """Compute derandomized conformal e-values from split-conformal scores.

    This low-level array interface trusts the caller to provide repetitions for
    the same test family in the same observation order. Repetitions are
    aggregated uniformly.

    Args:
        test_scores: Test anomaly scores. Shape ``(n_test,)`` for one split or
            ``(n_repetitions, n_test)`` for repeated splits.
        calib_scores: Calibration anomaly scores with matching split dimension.
        alpha_bh: Inner BH-style threshold for each split construction.
        tie_seed: ``None`` rejects tied scores. A non-negative integer
            reproducibly randomizes unique secondary ranks for ties.

    Returns:
        Aggregated e-values of shape ``(n_test,)``.

    Raises:
        TypeError: If ``tie_seed`` has an unsupported type.
        ValueError: If score inputs, ``alpha_bh``, or ``tie_seed`` are invalid,
            or tied scores are found when ``tie_seed`` is None.
    """
    return _e_value_core.compute_conformal_e_values(
        test_scores,
        calib_scores,
        alpha_bh=alpha_bh,
        tie_seed=tie_seed,
    )


def e_value_false_discovery_control(
    e_values: np.ndarray,
    *,
    alpha: float = 0.05,
) -> np.ndarray:
    """Apply the e-BH procedure to non-negative e-values.

    Args:
        e_values: Non-negative e-values; larger values are stronger evidence.
        alpha: Target FDR level in ``(0, 1)``.

    Returns:
        Boolean selection mask aligned with ``e_values``.
    """
    alpha_value = validate_probability("alpha", alpha)
    e_values_arr = _e_value_core.normalize_e_values(e_values)
    selected, _ = _e_value_core.e_bh_selection(e_values_arr, alpha=alpha_value)
    return selected


def select_conformal_e_values(
    results: Sequence[ConformalResult],
    *,
    alpha: float = 0.05,
    alpha_bh: float | None = None,
    tie_seed: int | None = None,
) -> EValueSelectionResult:
    """Select a fixed test family from repeated split-conformal results.

    Native detector provenance checks integrated, unweighted ``Split`` results
    and the recorded test-batch content and ordering. Supply unmodified snapshots:
    changes to their score arrays are not tracked. Manual or unstamped results
    are unsupported; expert callers can use :func:`conformal_e_values` directly.

    Args:
        results: Non-empty sequence of unmodified detector-produced snapshots.
        alpha: Target FDR level for the final e-BH procedure.
        alpha_bh: Inner threshold, defaulting to ``alpha / 10``.
        tie_seed: ``None`` rejects ties. A non-negative integer reproducibly
            randomizes unique secondary ranks for ties.

    Returns:
        Aggregated e-values, final e-BH mask, and diagnostics.

    Raises:
        TypeError: If ``results`` or ``tie_seed`` has an unsupported type.
        ValueError: If provenance, batch identity, score arrays, probabilities,
            or tied-score handling are unsupported.
    """
    alpha_value = validate_probability("alpha", alpha)
    test_scores, calib_scores = _e_value_core.scores_from_results(results)
    return _select_conformal_e_values_from_scores(
        test_scores,
        calib_scores,
        alpha=alpha_value,
        alpha_bh=alpha_bh,
        tie_seed=tie_seed,
    )


def _select_conformal_e_values_from_scores(
    test_scores: np.ndarray,
    calib_scores: np.ndarray,
    *,
    alpha: float,
    alpha_bh: float | None,
    tie_seed: int | None,
) -> EValueSelectionResult:
    """Select from repetition matrices whose construction scope is verified."""
    alpha_value = validate_probability("alpha", alpha)
    alpha_bh_value = alpha_value / 10.0 if alpha_bh is None else alpha_bh
    e_values = _e_value_core.compute_conformal_e_values(
        test_scores,
        calib_scores,
        alpha_bh=alpha_bh_value,
        tie_seed=tie_seed,
    )
    selected, e_threshold = _e_value_core.e_bh_selection(
        e_values,
        alpha=alpha_value,
    )
    return EValueSelectionResult(
        e_values=e_values,
        selected=selected,
        alpha=alpha_value,
        alpha_bh=float(alpha_bh_value),
        e_threshold=e_threshold,
        n_repetitions=int(test_scores.shape[0]),
        n_calibration=int(calib_scores.shape[1]),
        tie_seed=tie_seed,
    )


def weighted_false_discovery_control(
    result: ConformalResult | None,
    *,
    alpha: float = 0.05,
    pruning: Pruning = Pruning.DETERMINISTIC,
    seed: int | None = None,
) -> np.ndarray:
    """Apply weighted conformalized selection to a result bundle.

    The result must contain p-values, test and calibration scores, and matching
    non-negative weights for the same complete testing family. Validity also
    depends on the weighted-conformal covariate-shift assumptions.

    Args:
        result: Weighted detector result for the target family.
        alpha: Nominal FDR target in ``(0, 1)``.
        pruning: Deterministic, homogeneous-randomized, or
            heterogeneous-randomized WCS pruning rule.
        seed: Non-negative seed for randomized pruning, or None.

    Returns:
        Boolean selection mask aligned with the result's test rows.
    """
    p_values, test_scores, calib_scores, test_weights, calib_weights = (
        _wcs.extract_required_fields(result)
    )
    kde_support, use_self_weight = _wcs.extract_kde_support(result)
    return _wcs.run(
        p_values=p_values,
        test_scores=test_scores,
        calib_scores=calib_scores,
        test_weights=test_weights,
        calib_weights=calib_weights,
        alpha=alpha,
        pruning=pruning,
        seed=seed,
        kde_support=kde_support,
        include_self_weight=use_self_weight,
    )


def weighted_false_discovery_control_from_arrays(
    *,
    p_values: np.ndarray,
    test_scores: np.ndarray,
    calib_scores: np.ndarray,
    test_weights: np.ndarray,
    calib_weights: np.ndarray,
    alpha: float = 0.05,
    pruning: Pruning = Pruning.DETERMINISTIC,
    seed: int | None = None,
) -> np.ndarray:
    """Apply weighted conformalized selection to explicit arrays.

    This low-level API cannot verify provenance. All arrays must come from the
    same calibration construction and complete target family.

    Args:
        p_values: One p-value per test observation.
        test_scores: One anomalous-higher score per test observation.
        calib_scores: Calibration scores in the same orientation.
        test_weights: Non-negative target-density weights for test observations.
        calib_weights: Non-negative target-density weights for calibration
            observations.
        alpha: Nominal FDR target in ``(0, 1)``.
        pruning: WCS pruning rule.
        seed: Non-negative seed for randomized pruning, or None.

    Returns:
        Boolean selection mask aligned with the test arrays.
    """
    return _wcs.run(
        p_values=p_values,
        test_scores=test_scores,
        calib_scores=calib_scores,
        test_weights=test_weights,
        calib_weights=calib_weights,
        alpha=alpha,
        pruning=pruning,
        seed=seed,
    )


__all__ = [
    "CertifiedThreshold",
    "EValueSelectionResult",
    "FDPCertificate",
    "FPRCertificate",
    "Pruning",
    "conformal_e_values",
    "e_value_false_discovery_control",
    "select_conformal_e_values",
    "weighted_false_discovery_control",
    "weighted_false_discovery_control_from_arrays",
]
