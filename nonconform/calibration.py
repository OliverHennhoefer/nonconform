"""First-class conformal calibration and decision workflows for precomputed scores.

This module provides :class:`ScoreCalibrator`, the score-native counterpart to
:class:`~nonconform.detector.ConformalDetector` for anomaly scores produced
outside a scikit-learn or PyOD detector (for example, LLM judges, embedding
distances, PyTorch/JAX/ONNX models, or logged production score arrays).

It exposes the full conformal decision workflow directly on 1D score arrays or
pandas ``Series``:

- Conformal p-values (:meth:`ScoreCalibrator.compute_p_values` and
  :meth:`ScoreCalibrator.compute_p_value`), including ``Empirical``,
  ``ConditionalEmpirical``, ``Probabilistic``, group-conditional (Mondrian)
  ``groups=``, and precomputed importance weights.
- Batch FDR-controlled selection (:meth:`ScoreCalibrator.select`) via BH,
  Storey-BH, or weighted conformalized selection (WCS).
- Simultaneous raw-score FPR certificates (:meth:`ScoreCalibrator.fpr_bounds`)
  and simultaneous post-hoc FDP certificates (:meth:`ScoreCalibrator.fdp_bounds`).
- Native :class:`~nonconform.structures.ConformalResult` snapshots via
  :attr:`ScoreCalibrator.last_result`.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from nonconform.adapters import parse_score_polarity
from nonconform.scoring import BaseEstimation, ConditionalEmpirical, Empirical
from nonconform.structures import ConformalResult

from ._internal import Pruning, ScorePolarity, TieBreakMode
from ._internal.certificates import immutable_array, validate_scope
from ._internal.groups import (
    CalibrationGroups,
    as_group_labels,
    group_conditional_p_values,
)
from ._internal.p_value_selection import (
    adjusted_p_values,
    has_classical_floor,
    normalize_method,
    validate_storey_scope,
    warn_if_floor_blocks_discovery,
    warn_no_discoveries,
)
from ._internal.provenance import (
    CalibrationMode,
    EstimationFamily,
    ResultProvenance,
    StrategyFamily,
    batch_signature,
)
from ._internal.validation import (
    as_1d_numeric,
    validate_finite,
    validate_non_negative_finite,
    validate_optional_seed,
    validate_probability,
)

if TYPE_CHECKING:
    from nonconform.fdr import FDPCertificate, FPRCertificate

_WCS_PRUNING_SEED_DOMAIN = 0x574353  # ASCII "WCS"

ScorePolarityChoice = ScorePolarity | Literal["higher_is_anomalous", "higher_is_normal"]
ScoreInput = np.ndarray | pd.Series | Sequence[float]


def _derive_wcs_pruning_seed(seed: int | None) -> int | None:
    """Derive a deterministic WCS-pruning stream distinct from ``seed``."""
    if seed is None:
        return None
    seed_sequence = np.random.SeedSequence([seed, _WCS_PRUNING_SEED_DOMAIN])
    return int(seed_sequence.generate_state(1, dtype=np.uint64)[0])


def _extract_scores_with_index(
    name: str,
    values: Any,
    *,
    allow_empty: bool,
) -> tuple[np.ndarray, pd.Index | None]:
    """Validate 1D finite numeric scores and preserve a pandas Series index."""
    index = values.index if isinstance(values, pd.Series) else None
    arr = as_1d_numeric(name, values).astype(float, copy=True)
    validate_finite(name, arr)
    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} must contain at least one score.")
    return arr, index


def _validate_seed(seed: int | None) -> int | None:
    """Validate an optional non-negative integer random seed."""
    return validate_optional_seed("seed", seed)


def _validate_polarity(polarity: ScorePolarityChoice) -> ScorePolarity:
    """Resolve an explicit score polarity, rejecting implicit ``'auto'``."""
    if (
        polarity is None
        or polarity is ScorePolarity.AUTO
        or (isinstance(polarity, str) and polarity.strip().lower() == "auto")
    ):
        raise ValueError(
            "ScoreCalibrator requires an explicit score_polarity: "
            "'higher_is_anomalous' or 'higher_is_normal'."
        )
    resolved = parse_score_polarity(polarity)
    assert resolved is not None
    return resolved


def _orient_scores(scores: np.ndarray, polarity: ScorePolarity) -> np.ndarray:
    """Orient raw 1D scores into the internal anomalous-higher convention."""
    return -scores if polarity is ScorePolarity.HIGHER_IS_NORMAL else scores


class ScoreCalibrator:
    """Conformal calibrator for precomputed 1D anomaly scores.

    Use ``ScoreCalibrator`` when anomaly scores are produced externally (for
    example by an LLM judge, embedding distance, neural network, or SQL/Rust
    scoring pipeline) rather than by a wrapped scikit-learn or PyOD model.

    Calibration scores must come from known-normal reference observations scored
    by a **fixed** scoring rule that did not train or tune on the calibration
    set. Downstream finite-sample guarantees depend on exchangeability (or i.i.d.
    inliers for :meth:`fpr_bounds`) and on choosing error targets and procedures
    before inspecting test evidence.

    Examples:
        ```python
        import numpy as np
        from nonconform import ScoreCalibrator

        rng = np.random.default_rng(42)
        calib_scores = rng.normal(size=1000)
        test_scores = np.r_[rng.normal(size=18), rng.normal(loc=5.0, size=2)]

        calibrator = ScoreCalibrator.from_scores(calib_scores, seed=42)
        selected = calibrator.select(test_scores, alpha=0.05)
        print("selected indices:", np.flatnonzero(selected))
        ```
    """

    def __init__(
        self,
        *,
        estimation: BaseEstimation | None = None,
        score_polarity: ScorePolarityChoice = "higher_is_anomalous",
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> None:
        """Configure a precomputed-score conformal calibrator.

        Args:
            estimation: P-value estimation strategy (``Empirical()``,
                ``ConditionalEmpirical(...)``, or ``Probabilistic(...)``).
                Defaults to classical ``Empirical()``.
            score_polarity: Score direction of incoming raw scores, either
                ``"higher_is_anomalous"`` (default) or ``"higher_is_normal"``
                (scores are negated internally so larger values mean more
                anomalous).
            alpha: Default nominal FDR level in ``(0, 1)`` used by
                :meth:`select` when ``alpha`` is omitted. Defaults to ``0.05``.
            seed: Optional random seed passed to the estimation strategy and
                used for deterministic WCS pruning.
        """
        if estimation is not None and not isinstance(estimation, BaseEstimation):
            raise TypeError(
                "estimation must be a BaseEstimation instance or None; "
                f"got {type(estimation).__name__}."
            )
        self._score_polarity = _validate_polarity(score_polarity)
        self._alpha = validate_probability("alpha", alpha)
        self._seed = _validate_seed(seed)
        self._estimation: BaseEstimation = (
            Empirical() if estimation is None else deepcopy(estimation)
        )
        self._estimation.set_seed(self._seed)

        self._calibration_scores: np.ndarray | None = None
        self._calibration_groups: CalibrationGroups | None = None
        self._last_result: ConformalResult | None = None

    @classmethod
    def from_scores(
        cls,
        calibration_scores: ScoreInput,
        *,
        groups: Any = None,
        estimation: BaseEstimation | None = None,
        score_polarity: ScorePolarityChoice = "higher_is_anomalous",
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> ScoreCalibrator:
        """Construct and calibrate a ``ScoreCalibrator`` in one step.

        Args:
            calibration_scores: Nonempty 1D array or pandas ``Series`` of
                finite calibration scores from known-normal observations.
            groups: Optional group label for each calibration score for
                group-conditional (Mondrian) p-values.
            estimation: Optional p-value estimator. Defaults to ``Empirical()``.
            score_polarity: Direction of raw scores (``"higher_is_anomalous"``
                or ``"higher_is_normal"``).
            alpha: Default FDR target level in ``(0, 1)``. Defaults to ``0.05``.
            seed: Optional random seed.

        Returns:
            A calibrated :class:`ScoreCalibrator` ready for inference.
        """
        return cls(
            estimation=estimation,
            score_polarity=score_polarity,
            alpha=alpha,
            seed=seed,
        ).calibrate(calibration_scores, groups=groups)

    def __repr__(self) -> str:
        """Return a concise summary without dumping calibration arrays."""
        parts = [
            f"estimation={type(self._estimation).__name__}()",
            f"score_polarity={self._score_polarity.name.lower()!r}",
            f"alpha={self._alpha:g}",
        ]
        if self._calibration_scores is not None:
            parts.append(f"n_calibration={self._calibration_scores.size}")
            if self._calibration_groups is not None:
                parts.append(f"n_groups={len(self._calibration_groups.labels)}")
        else:
            parts.append("calibrated=False")
        return f"ScoreCalibrator({', '.join(parts)})"

    def _require_calibrated(self) -> np.ndarray:
        """Return normalized calibration scores or raise NotFittedError."""
        if self._calibration_scores is None:
            raise NotFittedError(
                "This ScoreCalibrator is not calibrated yet. Call calibrate() "
                "or construct it with ScoreCalibrator.from_scores()."
            )
        return self._calibration_scores

    def _require_group_scope(self) -> None:
        """Restrict group-conditional calibration to classical Empirical p-values."""
        if (
            not isinstance(self._estimation, Empirical)
            or isinstance(self._estimation, ConditionalEmpirical)
            or self._estimation._tie_break is not TieBreakMode.CLASSICAL
        ):
            raise ValueError(
                "groups= requires Empirical() p-values with "
                "tie_break='classical'. Conditional, randomized, and "
                "probabilistic p-values do not support groups."
            )

    def _result_provenance(
        self,
        *,
        weighted: bool,
        signature: Any,
    ) -> ResultProvenance:
        """Build native provenance for a score-calibrated result snapshot."""
        if isinstance(self._estimation, ConditionalEmpirical):
            estimation_family = EstimationFamily.CONDITIONAL_EMPIRICAL
            tie_break: TieBreakMode | None = self._estimation._tie_break
        elif isinstance(self._estimation, Empirical):
            estimation_family = EstimationFamily.EMPIRICAL
            tie_break = self._estimation._tie_break
        else:
            estimation_family = EstimationFamily.OTHER
            tie_break = None
        return ResultProvenance(
            strategy_family=StrategyFamily.SPLIT,
            estimation_family=estimation_family,
            weighted=weighted,
            calibration_mode=CalibrationMode.DETACHED,
            test_batch_signature=signature,
            tie_break=tie_break,
            grouped=self._calibration_groups is not None,
        )

    def calibrate(
        self,
        calibration_scores: ScoreInput,
        *,
        groups: Any = None,
    ) -> Self:
        """Store polarity-normalized calibration scores and optional groups.

        A calibration attempt clears previous state before validating inputs so
        a failed call cannot leave stale calibration evidence behind.

        Args:
            calibration_scores: Nonempty 1D array or pandas ``Series`` of
                finite calibration scores from known-normal reference items.
            groups: Optional group label per calibration score for Mondrian
                group-conditional conformal p-values.

        Returns:
            This ``ScoreCalibrator`` instance for method chaining.
        """
        if groups is not None:
            self._require_group_scope()
        self._calibration_scores = None
        self._calibration_groups = None
        self._last_result = None

        raw, _ = _extract_scores_with_index(
            "calibration_scores", calibration_scores, allow_empty=False
        )
        labels = (
            None
            if groups is None
            else as_group_labels(groups, n_rows=int(raw.shape[0]))
        )
        # Build every component before publishing state, so a failure (for
        # example unhashable group labels) leaves the calibrator uncalibrated.
        calibration_groups = (
            None
            if labels is None
            else CalibrationGroups.from_rows(labels, np.arange(raw.shape[0]))
        )
        normalized = _orient_scores(raw, self._score_polarity)
        self._calibration_scores = immutable_array(normalized)
        self._calibration_groups = calibration_groups
        return self

    def normalize_scores(self, scores: ScoreInput) -> np.ndarray | pd.Series:
        """Normalize raw scores into the internal anomalous-higher convention.

        Args:
            scores: 1D array or pandas ``Series`` of finite raw scores.

        Returns:
            Float64 scores oriented so larger values mean more anomalous.
            Returns a pandas ``Series`` with the original index when given a
            ``Series``, otherwise a NumPy ``ndarray``.
        """
        raw, index = _extract_scores_with_index("scores", scores, allow_empty=True)
        normalized = _orient_scores(raw, self._score_polarity)
        if index is not None:
            assert isinstance(scores, pd.Series)
            return pd.Series(normalized, index=index, name=scores.name)
        return normalized

    def _validate_weights(
        self,
        calib_weights: Any,
        test_weights: Any,
        *,
        n_calib: int,
        n_test: int,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Validate optional precomputed calibration/test importance weights."""
        if calib_weights is None and test_weights is None:
            return None
        if calib_weights is None or test_weights is None:
            raise ValueError(
                "Provide both calib_weights and test_weights for weighted mode, "
                "or omit both."
            )
        if self._calibration_groups is not None:
            raise ValueError(
                "Precomputed weights are unavailable with group-conditional "
                "calibration."
            )
        if isinstance(self._estimation, ConditionalEmpirical):
            raise ValueError(
                "ConditionalEmpirical does not support weighted conformal "
                "inference. Use Empirical() or Probabilistic() with weights."
            )
        w_cal = as_1d_numeric("calib_weights", calib_weights).astype(float, copy=True)
        w_test = as_1d_numeric("test_weights", test_weights).astype(float, copy=True)
        validate_non_negative_finite("calib_weights", w_cal)
        validate_non_negative_finite("test_weights", w_test)
        if w_cal.size != n_calib:
            raise ValueError(
                f"calib_weights must have length {n_calib} matching calibration "
                f"scores, got {w_cal.size}."
            )
        if w_test.size != n_test:
            raise ValueError(
                f"test_weights must have length {n_test} matching scores, "
                f"got {w_test.size}."
            )
        if n_test > 0 and float(np.sum(w_cal)) <= 0.0:
            raise ValueError(
                "calib_weights must have positive total weight for weighted inference."
            )
        return w_cal, w_test

    def compute_p_value(
        self,
        score: float,
        *,
        group: Any = None,
    ) -> float:
        """Compute one conformal p-value for a single scalar score.

        Updates :attr:`last_result` with the corresponding one-element snapshot
        and does not modify the calibration set.

        Args:
            score: Finite scalar anomaly score in the configured polarity.
            group: Group label required when calibrated with ``groups=``, and
                rejected otherwise.

        Returns:
            Conformal p-value (or score-tail estimate) as a Python ``float``.
        """
        self._require_calibrated()
        if isinstance(score, bool | np.bool_) or not np.ndim(score) == 0:
            raise ValueError("score must be a finite numeric scalar.")
        try:
            scalar = float(score)
        except (TypeError, ValueError) as exc:
            raise ValueError("score must be a finite numeric scalar.") from exc
        if not np.isfinite(scalar):
            raise ValueError("score must be a finite numeric scalar.")

        group_kwargs: dict[str, Any] = {}
        if group is not None:
            labels = np.empty(1, dtype=object)
            labels[0] = group
            group_kwargs["groups"] = labels
        p_values = self.compute_p_values(np.array([scalar]), **group_kwargs)
        return float(np.asarray(p_values).item())

    def compute_p_values(
        self,
        scores: ScoreInput,
        *,
        groups: Any = None,
        calib_weights: Any = None,
        test_weights: Any = None,
    ) -> np.ndarray | pd.Series:
        """Compute conformal p-values for a batch of precomputed scores.

        Args:
            scores: 1D array or pandas ``Series`` of finite raw test scores.
            groups: Group label per test score when calibrated with ``groups=``;
                required then and rejected otherwise.
            calib_weights: Optional non-negative importance weights aligned with
                ``calibration_scores`` for weighted conformal inference under
                covariate shift. Must be paired with ``test_weights``.
            test_weights: Optional non-negative importance weights aligned with
                ``scores``. Must be paired with ``calib_weights``.

        Returns:
            Conformal p-values (or strategy-defined tail estimates). Returns a
            pandas ``Series`` named ``"p_value"`` when ``scores`` is a
            ``Series``, otherwise a 1D NumPy ``ndarray``.
        """
        calib_scores = self._require_calibrated()
        raw, index = _extract_scores_with_index("scores", scores, allow_empty=True)
        norm_scores = _orient_scores(raw, self._score_polarity)

        if self._calibration_groups is None:
            if groups is not None:
                raise ValueError(
                    "groups= requires a ScoreCalibrator calibrated with groups."
                )
            test_codes = None
        else:
            if groups is None:
                raise ValueError(
                    "This ScoreCalibrator was calibrated with groups; pass test "
                    "group labels with groups= (group= for compute_p_value())."
                )
            test_codes = self._calibration_groups.encode(
                groups, n_rows=int(norm_scores.size)
            )

        weights = self._validate_weights(
            calib_weights,
            test_weights,
            n_calib=int(calib_scores.size),
            n_test=int(norm_scores.size),
        )
        weighted = weights is not None

        if norm_scores.size == 0:
            p_values = np.empty(0, dtype=float)
        elif self._calibration_groups is None:
            p_values = np.asarray(
                self._estimation.compute_p_values(norm_scores, calib_scores, weights),
                dtype=float,
            )
        else:
            assert test_codes is not None
            p_values = group_conditional_p_values(
                self._estimation,
                norm_scores,
                test_codes,
                calib_scores,
                self._calibration_groups.codes,
            )

        metadata: dict[str, Any] = {
            "nonconform": {
                "strategy": "PrecomputedScores",
                "estimation": type(self._estimation).__name__,
                "weighted": weighted,
            }
        }
        if norm_scores.size > 0 and hasattr(self._estimation, "get_metadata"):
            extra = self._estimation.get_metadata()
            if extra:
                metadata.update(extra)

        w_cal_copy = None if weights is None else weights[0].copy()
        w_test_copy = None if weights is None else weights[1].copy()
        result = ConformalResult(
            p_values=p_values.copy(),
            test_scores=norm_scores.copy(),
            calib_scores=calib_scores.copy(),
            test_weights=w_test_copy,
            calib_weights=w_cal_copy,
            metadata=metadata,
        )
        sig = batch_signature(norm_scores.reshape(-1, 1))
        result._provenance = self._result_provenance(weighted=weighted, signature=sig)
        result._index = index
        self._last_result = result

        if index is not None:
            return pd.Series(p_values, index=index, name="p_value")
        return p_values

    def select(
        self,
        scores: ScoreInput,
        *,
        alpha: float | None = None,
        method: Literal["bh", "storey"] = "bh",
        groups: Any = None,
        calib_weights: Any = None,
        test_weights: Any = None,
        pruning: Pruning = Pruning.DETERMINISTIC,
        seed: int | None = None,
    ) -> np.ndarray | pd.Series:
        """Select anomalies from a batch of precomputed scores with FDR control.

        Treats the entire ``scores`` batch as one multiple-testing family.
        Unweighted calls apply Benjamini-Hochberg (``method="bh"``) or Storey's
        adaptive BH (``method="storey"``). Weighted calls (when both
        ``calib_weights`` and ``test_weights`` are supplied) apply weighted
        conformalized selection (WCS).

        Args:
            scores: 1D array or pandas ``Series`` of finite raw test scores.
            alpha: Target FDR level in ``(0, 1)``. Defaults to ``self.alpha``.
            method: Unweighted selection method, ``"bh"`` (default) or
                ``"storey"``. Ignored in weighted mode (where ``method="storey"``
                is rejected).
            groups: Group labels per test score when calibrated with groups.
            calib_weights: Optional calibration importance weights for WCS.
            test_weights: Optional test importance weights for WCS.
            pruning: WCS pruning mode when weights are supplied. Defaults to
                ``Pruning.DETERMINISTIC``.
            seed: Optional random seed for WCS pruning. Defaults to ``self.seed``.

        Returns:
            Boolean selection mask. Returns a pandas ``Series`` named
            ``"selected"`` when ``scores`` is a ``Series``, otherwise a 1D
            NumPy ``ndarray``.
        """
        from nonconform.fdr import weighted_false_discovery_control

        calib_scores = self._require_calibrated()
        eff_alpha = (
            self._alpha if alpha is None else validate_probability("alpha", alpha)
        )
        normalized_method = normalize_method(method)
        weighted = calib_weights is not None or test_weights is not None

        if normalized_method == "storey":
            if weighted:
                raise ValueError(
                    "method='storey' is unavailable in weighted mode. "
                    "Weighted select() uses weighted conformalized selection."
                )
            validate_storey_scope(
                self._result_provenance(weighted=False, signature=None)
            )

        p_out = self.compute_p_values(
            scores,
            groups=groups,
            calib_weights=calib_weights,
            test_weights=test_weights,
        )
        index = p_out.index if isinstance(p_out, pd.Series) else None
        result = self._last_result
        assert result is not None and result.p_values is not None

        if weighted:
            selection_seed = self._seed if seed is None else _validate_seed(seed)
            if result.p_values.size == 0:
                mask = np.empty(0, dtype=bool)
            else:
                mask = weighted_false_discovery_control(
                    result=result,
                    alpha=eff_alpha,
                    pruning=pruning,
                    seed=_derive_wcs_pruning_seed(selection_seed),
                )
        else:
            p_values = np.asarray(result.p_values, dtype=float)
            n_calibration = int(calib_scores.size)
            mask = (
                adjusted_p_values(
                    p_values, method=normalized_method, n_calibration=n_calibration
                )
                <= eff_alpha
            )
            if p_values.size and not mask.any():
                floor_blocked = False
                classical = has_classical_floor(result._provenance)
                if classical:
                    floor_n = n_calibration
                    if self._calibration_groups is not None:
                        test_codes = self._calibration_groups.encode(
                            groups, n_rows=p_values.size
                        )
                        floor_n = int(self._calibration_groups.counts[test_codes].max())
                    floor_blocked = warn_if_floor_blocks_discovery(
                        p_values,
                        alpha=eff_alpha,
                        method=normalized_method,
                        n_calibration=floor_n,
                        grouped=self._calibration_groups is not None,
                    )
                if not floor_blocked:
                    warn_no_discoveries(
                        p_values,
                        alpha=eff_alpha,
                        method=normalized_method,
                        n_calibration=n_calibration,
                        suggest_fpr_bounds=self._calibration_groups is None,
                        calibration_ruled_out=classical
                        and self._calibration_groups is None,
                    )

        if index is not None:
            return pd.Series(mask, index=index, name="selected")
        return mask

    def fpr_bounds(self, *, confidence: float = 0.95) -> FPRCertificate:
        """Return a simultaneous raw-score false-positive-rate certificate.

        Built directly from the polarity-normalized calibration scores without
        mutating :attr:`last_result`. Supports ungrouped calibration scores
        independently of ``estimation``.

        Note:
            Thresholds on the returned certificate use the internal
            anomalous-higher convention (matching :meth:`normalize_scores`).

        Args:
            confidence: Simultaneous coverage probability in ``(0, 1)``.

        Returns:
            An immutable :class:`~nonconform.fdr.FPRCertificate`.
        """
        from nonconform.fdr import FPRCertificate

        calib_scores = self._require_calibrated()
        validate_scope(
            self._result_provenance(weighted=False, signature=None),
            procedure="fpr_bounds",
        )
        return FPRCertificate.from_scores(calib_scores, confidence=confidence)

    def fdp_bounds(
        self,
        scores: ScoreInput,
        *,
        confidence: float = 0.95,
    ) -> FDPCertificate:
        """Compute p-values once and return a simultaneous FDP certificate.

        Supports ungrouped ``Empirical`` calibration scores. Updates
        :attr:`last_result` with the batch snapshot.

        Args:
            scores: Nonempty 1D array or pandas ``Series`` of finite test scores.
            confidence: Simultaneous coverage probability in ``(0, 1)``.

        Returns:
            An immutable :class:`~nonconform.fdr.FDPCertificate`.
        """
        self._require_calibrated()
        validate_scope(
            self._result_provenance(weighted=False, signature=None),
            procedure="fdp_bounds",
        )
        self.compute_p_values(scores)
        assert self._last_result is not None
        return self._last_result.fdp_bounds(confidence=confidence)

    @property
    def is_calibrated(self) -> bool:
        """Whether calibration scores have been supplied."""
        return self._calibration_scores is not None

    @property
    def n_calibration(self) -> int:
        """Number of stored calibration scores."""
        return int(self._require_calibrated().size)

    @property
    def calibration_scores(self) -> np.ndarray:
        """Read-only copy of polarity-normalized calibration scores."""
        return immutable_array(self._require_calibrated())

    @property
    def calibration_groups(self) -> np.ndarray | None:
        """Copy of calibration group labels, or ``None`` if ungrouped."""
        if self._calibration_groups is None:
            return None
        return self._calibration_groups.calibration_labels()

    @property
    def score_polarity(self) -> ScorePolarity:
        """Configured raw-score direction."""
        return self._score_polarity

    @property
    def estimation(self) -> BaseEstimation:
        """Configured p-value estimation strategy."""
        return self._estimation

    @property
    def alpha(self) -> float:
        """Default nominal FDR level."""
        return self._alpha

    @property
    def seed(self) -> int | None:
        """Configured random seed, or ``None``."""
        return self._seed

    @property
    def last_result(self) -> ConformalResult | None:
        """Defensive copy of the latest p-value or selection snapshot."""
        return None if self._last_result is None else self._last_result.copy()


__all__ = [
    "ScoreCalibrator",
]
