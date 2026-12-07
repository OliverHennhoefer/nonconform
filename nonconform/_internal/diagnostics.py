"""Private mathematical primitives for discovery feasibility and diagnostics."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import ksone

from .conditional_calibration import calibrate_conditional_p_values
from .constants import Pruning, TieBreakMode
from .validation import (
    validate_positive_integer,
    validate_probability,
)

if TYPE_CHECKING:
    from nonconform.scoring import BaseEstimation, ConditionalEmpirical

_MAX_CALIBRATION_SEARCH = 10_000_000_000
_SMALL_N_LINEAR_LIMIT = 32
_RANDOMIZED_AVERAGING_DRAWS = 32
_DIAGNOSTIC_DEFAULT_SEED = 0xD1A6  # Deterministic diagnostic seed when none given


def classical_p_min(n_calib: int) -> float:
    """Return the classical split-conformal p-value floor ``1 / (n + 1)``."""
    n = validate_positive_integer("n_calib", n_calib)
    return 1.0 / (n + 1)


def conditional_p_grid(
    n_calib: int,
    estimation: ConditionalEmpirical,
    *,
    single_floor: bool = False,
) -> np.ndarray:
    """Evaluate a ``ConditionalEmpirical`` map on the classical conformal grid."""
    n = validate_positive_integer("n_calib", n_calib)
    if single_floor:
        raw = np.array([1.0 / (n + 1)], dtype=float)
    else:
        raw = np.arange(1, n + 2, dtype=float) / (n + 1)
    return _apply_conditional_map(raw, n, estimation)


def conditional_p_infimum(n_calib: int, estimation: ConditionalEmpirical) -> float:
    """Return the conditional map at a raw p-value of zero.

    Randomized base p-values can approach zero, but the conditional calibration
    map is applied afterwards, so ``h(0)`` lower-bounds every attainable
    output (for example DKWM adds a fixed ``O(sqrt(log(1/delta) / n))`` term).
    """
    n = validate_positive_integer("n_calib", n_calib)
    return float(_apply_conditional_map(np.zeros(1, dtype=float), n, estimation)[0])


def storey_min_null_proportion(n_calib: int, n_test: int) -> float:
    """Return the smallest null proportion Storey's estimator can produce.

    ``storey_null_proportion`` returns ``(1 + #{p >= lambda}) / (m (1 - lambda))``,
    which is smallest when no p-value reaches ``lambda``.
    """
    from .p_value_selection import _storey_grid_index

    n = validate_positive_integer("n_calib", n_calib)
    m = validate_positive_integer("n_test", n_test)
    return (n + 1) / (m * (n + 1 - _storey_grid_index(n)))


def _apply_conditional_map(
    raw: np.ndarray, n: int, estimation: ConditionalEmpirical
) -> np.ndarray:
    """Evaluate a ``ConditionalEmpirical`` calibration map at raw p-values."""
    cached_fs = (
        estimation._mc_correction_cache.get((n, estimation._delta))
        if estimation._method == "mc"
        else None
    )
    rng = np.random.default_rng(
        _DIAGNOSTIC_DEFAULT_SEED if estimation._seed is None else estimation._seed
    )
    adjusted, _ = calibrate_conditional_p_values(
        raw,
        n_calibration=n,
        delta=estimation._delta,
        method=estimation._method,
        simes_kden=estimation._simes_kden,
        fs_correction=cached_fs,
        rng=rng,
        mc_num_simulations=estimation._mc_num_simulations,
    )
    return adjusted


def bh_min_feasible_rank(p_min: float, n_test: int, alpha: float) -> int:
    """Return the smallest BH rank ``k >= 1`` satisfying ``p_min <= alpha * k / m``."""
    m = validate_positive_integer("n_test", n_test)
    alpha_val = validate_probability("alpha", alpha)
    if p_min <= 0.0:
        return 1
    # Exact arithmetic when p_min is 1 / (n + 1) is handled by callers; here use
    # tight tolerance to avoid floating-point overshoot at exact grid multiples.
    ratio = (m * p_min) / alpha_val
    return max(1, math.ceil(ratio * (1.0 - 1e-12)))


def exact_classical_k_min(n_calib: int, n_test: int, alpha: float) -> int:
    """Return exact ``k_min = ceil(m / (alpha * (n + 1)))`` via rational math."""
    n = validate_positive_integer("n_calib", n_calib)
    m = validate_positive_integer("n_test", n_test)
    alpha_val = validate_probability("alpha", alpha)
    level = Fraction(str(alpha_val))
    return max(1, math.ceil(Fraction(m, n + 1) / level))


def exact_bh_power_ceiling(
    n_calib: int,
    n_test: int,
    n_anomalies: int,
    alpha: float,
    *,
    p_grid: np.ndarray | None = None,
) -> float:
    """Exact finite-sample BH power ceiling under perfect score separation.

    Implements Corollary 2 of Hennhöfer and Preisach (arXiv:2603.23205v2):
    when all ``m1`` anomalous p-values attain the grid floor ``p_grid[0]``,
    the ``n`` calibration scores and ``m0 = m - m1`` null test scores are
    interleaved uniformly at random in descending score order. After ``c``
    calibration scores, the ``j``-th null test score has p-value ``p_grid[c]``
    and crosses BH at rank ``m1 + j`` when ``p_grid[c] <= alpha * (m1 + j) / m``.

    When ``p_grid`` is ``None``, exact rational arithmetic is used for the
    classical grid ``(c + 1) / (n + 1)``.
    """
    n = validate_positive_integer("n_calib", n_calib)
    m = validate_positive_integer("n_test", n_test)
    m1 = validate_positive_integer("n_anomalies", n_anomalies)
    if m1 > m:
        raise ValueError(f"n_anomalies ({m1}) cannot exceed n_test ({m}).")
    alpha_val = validate_probability("alpha", alpha)
    m0 = m - m1

    if p_grid is None:
        level = Fraction(str(alpha_val))
        denom = level * (n + 1)
        if Fraction(m) <= denom * m1:
            return 1.0
        if Fraction(m) > denom * m:
            return 0.0

        def _min_crossing_j(c: int) -> int:
            # Smallest j >= 1 with m * (c + 1) <= level * (n + 1) * (m1 + j).
            needed = math.ceil(Fraction(m * (c + 1)) / denom) - m1
            return max(1, needed)

        max_c = min(n, math.floor(denom) - 1)
    else:
        grid = np.asarray(p_grid, dtype=float)
        if grid.shape != (n + 1,):
            raise ValueError(f"p_grid must have length n_calib + 1 ({n + 1}).")
        if grid[0] <= alpha_val * m1 / m:
            return 1.0
        if grid[0] > alpha_val:
            return 0.0

        def _min_crossing_j(c: int) -> int:
            needed = math.ceil((m * float(grid[c]) / alpha_val) * (1.0 - 1e-12)) - m1
            return max(1, needed)

        feasible_c = np.flatnonzero(grid <= alpha_val)
        max_c = int(feasible_c[-1])

    no_crossing = np.zeros(m0 + 1, dtype=float)
    no_crossing[0] = 1.0
    ceiling = 0.0
    for c in range(max_c + 1):
        j_cross = _min_crossing_j(c)
        remaining_cal = n - c
        for j in range(m0):
            mass = no_crossing[j]
            if mass == 0.0:
                continue
            rem_null = m0 - j
            null_next = rem_null / (remaining_cal + rem_null)
            if j + 1 >= j_cross:
                ceiling += mass * null_next
            else:
                no_crossing[j + 1] += mass * null_next
            no_crossing[j] = mass * (1.0 - null_next)
        if no_crossing[:m0].sum() < 1e-18:
            break
    return float(min(1.0, max(0.0, ceiling)))


def min_calib_for_bh(
    n_test: int,
    alpha: float,
    *,
    n_anomalies: int = 1,
    estimation: BaseEstimation | None = None,
) -> int:
    """Return smallest ``n_calib >= 1`` making rank ``n_anomalies`` feasible."""
    from nonconform.scoring import ConditionalEmpirical, Empirical

    m = validate_positive_integer("n_test", n_test)
    m1 = validate_positive_integer("n_anomalies", n_anomalies)
    if m1 > m:
        raise ValueError(f"n_anomalies ({m1}) cannot exceed n_test ({m}).")
    alpha_val = validate_probability("alpha", alpha)

    if estimation is None or (
        type(estimation) is Empirical
        and estimation._tie_break is TieBreakMode.CLASSICAL
    ):
        level = Fraction(str(alpha_val))
        ratio = Fraction(m, m1) / level
        return max(1, math.ceil(ratio) - 1)

    if isinstance(estimation, ConditionalEmpirical):
        if estimation._tie_break is not TieBreakMode.CLASSICAL:
            raise ValueError(
                "min_calibration_size() requires tie_break='classical' for "
                "ConditionalEmpirical."
            )
        if estimation._method == "mc":
            raise ValueError(
                "min_calibration_size() does not support ConditionalEmpirical("
                "method='mc') because its envelope uses Monte Carlo simulation. "
                "Use method='simes', 'asymptotic', or 'dkwm' for exact planning."
            )
        threshold = alpha_val * m1 / m

        def _floor_at(n_val: int) -> float:
            return float(conditional_p_grid(n_val, estimation, single_floor=True)[0])

        # Check small n directly to avoid any non-monotonicity at the n=17
        # DKWM fallback boundary for asymptotic calibration.
        for candidate in range(1, _SMALL_N_LINEAR_LIMIT + 1):
            if _floor_at(candidate) <= threshold:
                return candidate

        lo = _SMALL_N_LINEAR_LIMIT
        hi = max(lo * 2, math.ceil(m / (alpha_val * m1)))
        while True:
            if hi > _MAX_CALIBRATION_SEARCH:
                raise ValueError(
                    "Required calibration size exceeds supported search bound "
                    f"({_MAX_CALIBRATION_SEARCH:,}) for threshold {threshold:.3g}."
                )
            if _floor_at(hi) <= threshold:
                break
            lo = hi
            hi *= 2
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _floor_at(mid) <= threshold:
                hi = mid
            else:
                lo = mid
        return hi

    raise ValueError(
        "min_calibration_size() for BH supports classical Empirical() or "
        f"ConditionalEmpirical(); got {type(estimation).__name__}."
    )


def min_calib_for_fpr(target_fpr: float, *, confidence: float = 0.95) -> int:
    """Return smallest ``n_calib >= 1`` with finite ``FPRCertificate`` threshold."""
    fpr = validate_probability("target_fpr", target_fpr)
    conf = validate_probability("confidence", confidence)

    def _ks_floor(n_val: int) -> float:
        return float(ksone.ppf(conf, n_val))

    if _ks_floor(1) <= fpr:
        return 1

    # Massart's one-sided DKW inequality guarantees ksone.ppf(conf, n) <=
    # sqrt(ln(1/(1-conf)) / (2n)), giving a strict initial upper bound.
    lo = 1
    hi = max(2, math.ceil(math.log(1.0 / (1.0 - conf)) / (2.0 * fpr * fpr)))
    if hi > _MAX_CALIBRATION_SEARCH:
        raise ValueError(
            "Required calibration size exceeds supported search bound "
            f"({_MAX_CALIBRATION_SEARCH:,}) for target_fpr={fpr:.3g}."
        )
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if _ks_floor(mid) <= fpr:
            hi = mid
        else:
            lo = mid
    return hi


def weighted_weight_diagnostics(
    calib_weights: np.ndarray,
    test_weights: np.ndarray,
    *,
    alpha: float,
) -> tuple[float, dict[str, float], int, bool]:
    """Compute descriptive weight concentration and self-atom markers.

    Returns ``(n_eff, summary_dict, bh_marker_k_min, bh_marker_any_feasible)``.
    Matches Section 5.2 of Hennhöfer and Preisach (arXiv:2603.23205v2):
    these are descriptive markers of weight concentration and test self-atoms,
    not an exact WCS rejection boundary.
    """
    w_cal = np.asarray(calib_weights, dtype=float).ravel()
    w_test = np.asarray(test_weights, dtype=float).ravel()
    m = w_test.size
    sum_cal = float(np.sum(w_cal))
    sum_sq_cal = float(np.sum(w_cal * w_cal))
    n_eff = 0.0 if sum_sq_cal <= 0.0 else (sum_cal * sum_cal) / sum_sq_cal
    max_cal_share = (
        0.0 if sum_cal <= 0.0 or w_cal.size == 0 else float(np.max(w_cal) / sum_cal)
    )
    eff_ratio = 0.0 if w_cal.size == 0 else n_eff / w_cal.size

    if m == 0:
        return (
            n_eff,
            {
                "min": 0.0,
                "median": 0.0,
                "max": 0.0,
                "fraction_above_alpha_over_m": 0.0,
                "fraction_above_alpha": 0.0,
                "max_calib_weight_share": max_cal_share,
                "effective_sample_size_ratio": eff_ratio,
            },
            1,
            False,
        )

    denom = sum_cal + w_test
    p_min_j = np.where(denom > 0.0, w_test / denom, 1.0)
    sorted_p_min = np.sort(p_min_j)
    thresholds = alpha * np.arange(1, m + 1, dtype=float) / m
    feasible = np.flatnonzero(sorted_p_min <= thresholds)
    any_feasible = bool(feasible.size > 0)
    k_min = int(feasible[0] + 1) if any_feasible else m + 1

    summary = {
        "min": float(np.min(p_min_j)),
        "median": float(np.median(p_min_j)),
        "max": float(np.max(p_min_j)),
        "fraction_above_alpha_over_m": float(np.mean(p_min_j > alpha / m)),
        "fraction_above_alpha": float(np.mean(p_min_j > alpha)),
        "max_calib_weight_share": max_cal_share,
        "effective_sample_size_ratio": eff_ratio,
    }
    return n_eff, summary, k_min, any_feasible


def compute_score_tail_metrics(
    inlier_scores: np.ndarray,
    anomaly_scores: np.ndarray,
    calib_scores: np.ndarray,
    *,
    tail_fpr: float,
) -> dict[str, Any]:
    """Compute AUROC, tail recall at ``tail_fpr``, and calibration-max stats."""
    from sklearn.metrics import roc_auc_score

    inliers = np.asarray(inlier_scores, dtype=float).ravel()
    anomalies = np.asarray(anomaly_scores, dtype=float).ravel()
    calib = np.asarray(calib_scores, dtype=float).ravel()

    auroc: float | None = None
    tail_recall: float | None = None
    if inliers.size > 0 and anomalies.size > 0:
        y_comb = np.concatenate(
            (np.zeros(inliers.size, dtype=int), np.ones(anomalies.size, dtype=int))
        )
        s_comb = np.concatenate((inliers, anomalies))
        auroc = float(roc_auc_score(y_comb, s_comb))
        quantile = float(np.clip(1.0 - tail_fpr, 0.0, 1.0))
        threshold = float(np.quantile(inliers, quantile, method="higher"))
        tail_recall = float(np.mean(anomalies > threshold))

    if calib.size > 0 and anomalies.size > 0:
        calib_max = float(np.max(calib))
        frac_above = float(np.mean(anomalies > calib_max))
        frac_at = float(np.mean(anomalies == calib_max))
        calib_max_ties = int(np.count_nonzero(calib == calib_max))
    else:
        frac_above = 0.0
        frac_at = 0.0
        calib_max_ties = 0

    return {
        "auroc": auroc,
        "tail_recall": tail_recall,
        "fraction_above_calib_max": frac_above,
        "fraction_at_calib_max": frac_at,
        "calib_max_tie_count": calib_max_ties,
    }


def evaluate_randomized_bh(
    test_scores: np.ndarray,
    calib_scores: np.ndarray,
    y_true: np.ndarray,
    *,
    alpha: float,
    seed: int | None,
    n_draws: int = _RANDOMIZED_AVERAGING_DRAWS,
) -> tuple[float, float, int]:
    """Average randomized classical conformal BH power/FDP over fixed draws."""
    from scipy.stats import false_discovery_control

    from nonconform.scoring import calculate_p_val

    from .math_utils import false_discovery_rate, statistical_power

    rng = np.random.default_rng(_DIAGNOSTIC_DEFAULT_SEED if seed is None else seed)
    powers: list[float] = []
    fdps: list[float] = []
    counts: list[int] = []
    for _ in range(n_draws):
        p_vals = calculate_p_val(
            test_scores, calib_scores, tie_break=TieBreakMode.RANDOMIZED, rng=rng
        )
        mask = false_discovery_control(p_vals, method="bh") <= alpha
        powers.append(statistical_power(y_true, mask))
        fdps.append(false_discovery_rate(y_true, mask))
        counts.append(int(np.sum(mask)))
    return (
        float(np.mean(powers)),
        float(np.mean(fdps)),
        round(float(np.mean(counts))),
    )


def evaluate_wcs_pruning(
    p_values: np.ndarray,
    test_scores: np.ndarray,
    calib_scores: np.ndarray,
    test_weights: np.ndarray,
    calib_weights: np.ndarray,
    y_true: np.ndarray,
    *,
    alpha: float,
    pruning: Pruning,
    seed: int | None,
    kde_support: tuple[np.ndarray, np.ndarray, float] | None = None,
    include_self_weight: bool = True,
    n_draws: int = _RANDOMIZED_AVERAGING_DRAWS,
) -> tuple[float, float, int]:
    """Evaluate WCS under a pruning mode (averaged for randomized pruning)."""
    from . import wcs as _wcs
    from .math_utils import false_discovery_rate, statistical_power

    inputs = _wcs._normalize_inputs(
        p_values, test_scores, calib_scores, test_weights, calib_weights
    )
    sum_calib_weight, calib_mass = _wcs._calibration_mass(inputs, kde_support)
    rejection_sizes = _wcs._rejection_sizes(
        inputs,
        alpha=alpha,
        sum_calib_weight=sum_calib_weight,
        calib_mass_strictly_above=calib_mass,
        include_self_weight=include_self_weight,
        show_progress=False,
    )
    n_test = inputs.test_scores.size
    first_selection = np.flatnonzero(
        inputs.p_values <= alpha * rejection_sizes / n_test
    )
    if first_selection.size == 0:
        return 0.0, 0.0, 0

    draws = 1 if pruning is Pruning.DETERMINISTIC else n_draws
    rng = np.random.default_rng(_DIAGNOSTIC_DEFAULT_SEED if seed is None else seed)
    powers: list[float] = []
    fdps: list[float] = []
    counts: list[int] = []
    for _ in range(draws):
        final_indices = _wcs._prune(
            first_selection, rejection_sizes[first_selection], pruning, rng
        )
        mask = np.zeros(n_test, dtype=bool)
        mask[final_indices] = True
        powers.append(statistical_power(y_true, mask))
        fdps.append(false_discovery_rate(y_true, mask))
        counts.append(int(np.sum(mask)))
    return (
        float(np.mean(powers)),
        float(np.mean(fdps)),
        round(float(np.mean(counts))),
    )


def evaluate_weighted_randomized_wcs(
    test_scores: np.ndarray,
    calib_scores: np.ndarray,
    test_weights: np.ndarray,
    calib_weights: np.ndarray,
    y_true: np.ndarray,
    *,
    alpha: float,
    pruning: Pruning,
    seed: int | None,
    n_draws: int = _RANDOMIZED_AVERAGING_DRAWS,
) -> tuple[float, float, int]:
    """Evaluate randomized weighted conformal p-values with WCS."""
    from nonconform.scoring import calculate_weighted_p_val

    from . import wcs as _wcs
    from .math_utils import false_discovery_rate, statistical_power

    rng = np.random.default_rng(_DIAGNOSTIC_DEFAULT_SEED if seed is None else seed)
    powers: list[float] = []
    fdps: list[float] = []
    counts: list[int] = []
    for _ in range(n_draws):
        p_vals = calculate_weighted_p_val(
            test_scores,
            calib_scores,
            test_weights,
            calib_weights,
            tie_break=TieBreakMode.RANDOMIZED,
            rng=rng,
        )
        mask = _wcs.run(
            p_values=p_vals,
            test_scores=test_scores,
            calib_scores=calib_scores,
            test_weights=test_weights,
            calib_weights=calib_weights,
            alpha=alpha,
            pruning=pruning,
            seed=None,
            rng=rng,
            show_progress=False,
        )
        powers.append(statistical_power(y_true, mask))
        fdps.append(false_discovery_rate(y_true, mask))
        counts.append(int(np.sum(mask)))
    return (
        float(np.mean(powers)),
        float(np.mean(fdps)),
        round(float(np.mean(counts))),
    )
