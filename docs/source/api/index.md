---
description: "Public API reference for nonconform, covering discovery, sequential monitoring, calibration, weighting, FDR control, metrics, and shared types."
---

# API Reference

Reference documentation for the complete 2.x public module surface of `nonconform`.
For the statistical assumptions and decision context behind an API, follow the
linked user-guide page before relying on a guarantee.

## Start Here

If you are looking for task-oriented call sequences, start with
[Common Workflows](common_workflows.md).

For the public compatibility contract, see
[API Stability](stability.md).

## Detector

::: nonconform.detector
    options:
      show_root_heading: true
      heading_level: 3

## Precomputed-Score Calibration

First-class conformal calibration, FDR-controlled selection (BH, Storey-BH, and
weighted WCS), and simultaneous FPR/FDP certification directly on precomputed
1D anomaly scores (for example LLM judges, embedding distances, or external
model outputs).

::: nonconform.calibration
    options:
      show_root_heading: true
      heading_level: 3

## Resampling Strategies

::: nonconform.resampling
    options:
      show_root_heading: true
      heading_level: 3

## P-Value Estimation

::: nonconform.scoring
    options:
      show_root_heading: true
      heading_level: 3

## Weight Estimation

::: nonconform.weighting
    options:
      show_root_heading: true
      heading_level: 3

## FDR Control

Includes raw-score FPR certificates, post-hoc FDP bounds, derandomized e-value
selection, and weighted low-level expert APIs (`weighted_false_discovery_control`).
For batch workflows, prefer `ConformalDetector.select(...)`. With
`DerandomizedSplits`, it applies e-BH and exposes evidence through
`last_selection_result`; standalone e-value functions remain available for
expert use.
For simultaneous realized-FDP certification, use
`detector.fdp_bounds(x, confidence=0.95)` or
`result.fdp_bounds(confidence=0.95)`; both return an immutable `FDPCertificate`
using the default MC-THC envelope with fresh sampling once. The confidence
statement is joint over data and independent Monte Carlo sampling.
`FDPCertificate.from_p_values(...)` is the explicit expert array interface for
method settings and reproducible simulations. A fixed seed does not confer a
separate conditional coverage guarantee; do not cherry-pick constructions.
For a simultaneous raw-score false-positive-rate curve, use
`detector.fpr_bounds()` or `result.fpr_bounds()`; both return an immutable
`FPRCertificate`. `FPRCertificate.from_scores(...)` is the explicit expert
calibration-score interface, and `FPRCertificate.export_threshold(...)` exports
a single certified cutoff as a portable, strict RFC 8259 JSON
`CertifiedThreshold` artifact preserving bit-exact `float64` precision and
raw-score polarity. The certificate uses the deterministic finite-sample
one-sided KS distribution and supports unweighted `Split` calibration independently
of the p-value estimator. See the
[FPR guarantee scope](../user_guide/fdr_control.md#raw-score-false-alarm-control)
for its calibration-conditional coverage and sample-size requirements.
See the [FDP migration notes](../user_guide/fdr_control.md#migration-from-the-previous-fdp-api)
for the intentional replacement of the previous FDP-specific API.

::: nonconform.fdr
    options:
      show_root_heading: true
      heading_level: 3

## Discovery Diagnostics

Label-free setup feasibility planning (`diagnose_setup`, `power_ceiling`,
`min_calibration_size`) and labeled validation bottleneck attribution
(`diagnose_bottleneck`), also accessible through `ConformalDetector.diagnose(...)`.
Diagnostics never mutate detector state and do not confer a guarantee to
post-hoc changes on the same evaluation batch; use them to plan calibration
budgets or diagnose design limits on fresh data.

::: nonconform.diagnostics
    options:
      show_root_heading: true
      heading_level: 3

## Martingales

::: nonconform.martingales
    options:
      show_root_heading: true
      heading_level: 3

## Sequential Monitoring

::: nonconform.monitoring
    options:
      show_root_heading: true
      heading_level: 3

## Metrics

::: nonconform.metrics
    options:
      show_root_heading: true
      heading_level: 3

## Enumerations

::: nonconform.enums
    options:
      show_root_heading: true
      heading_level: 3

## Data Structures

::: nonconform.structures
    options:
      show_root_heading: true
      heading_level: 3

## Adapters

::: nonconform.adapters
    options:
      show_root_heading: true
      heading_level: 3
