# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.3.0] - 2026-12-07

### Added

- Added `ScoreCalibrator` (in `nonconform.calibration` and exported at the
  package root `nonconform.ScoreCalibrator`) for first-class conformal
  calibration, p-values, BH/Storey-BH/WCS selection, Mondrian groups, and
  FPR/FDP certification directly on precomputed 1D anomaly scores without
  wrapping an `AnomalyDetector`.
- Added `CertifiedThreshold` (in `nonconform.fdr`) and
  `FPRCertificate.export_threshold(...)` for portable, strict RFC 8259 JSON
  threshold export and reload (`to_dict`, `from_dict`, `to_json`, `from_json`,
  `save`, `load`, `select`, `is_anomalous`, `rule_expression`) with bit-exact
  `float64` hex serialization, explicit `±inf` encoding, raw-score polarity
  conversion, and JSON-validated audit metadata.
- Added `nonconform.diagnostics` (`power_ceiling`, `min_calibration_size`,
  `diagnose_setup`, `diagnose_bottleneck`, `SetupDiagnostics`,
  `BottleneckDiagnostics`, `AlternativeOutcome`) and the
  `ConformalDetector.diagnose(...)` convenience method for label-free setup
  feasibility planning and labeled validation bottleneck attribution across
  scoring, calibration, and selection regimes (following Hennhöfer and
  Preisach, arXiv:2603.23205v2).
- Example notebooks for the new features: `precomputed_scores.ipynb`
  (`ScoreCalibrator`), `threshold_export.ipynb` (`CertifiedThreshold`) and
  `discovery_diagnostics.ipynb` (`nonconform.diagnostics`), each covered by a
  smoke test and linked from the examples page.

### Changed

- Empty `select()` warnings on `nonconform.fdr` now cover all batch discovery
  modes: classical `Empirical` (including grouped calibration),
  `ConditionalEmpirical` with `tie_break="classical"` (checking the adjusted
  floor `h(1 / (n + 1))`), weighted mode (reporting calibration `n_eff` and
  weighted self-atom concentration), and `DerandomizedSplits` (checking the
  per-split e-value cap `n_calib + 1` against `m / alpha`). Selection results
  are unchanged.

## [2.2.0] - 2026-12-07

### Added

- Strategies print as the call that configured them, listing only arguments
  that differ from the defaults, for example `Split(n_calib=0.2)`,
  `CrossValidation(k=10)` or `JackknifeBootstrap()`, instead of a memory
  address.
- `JackknifeBootstrap.mode` now exposes the configured retention mode
  (`"plus"` or `"single_model"`), matching `CrossValidation.mode`.
- `FDPCertificate` now supports `pickle` and `copy.deepcopy`, preserving its
  prepared envelope without resampling.

### Changed

- `Split()` without `n_calib` now holds out half of the rows passed to `fit()`
  for calibration, rounded down, instead of 10%. This also applies when
  `ConformalDetector` is created without a strategy. `select()` can flag a lone
  anomaly only when `n_calib >= batch_size / alpha`, and the batch size is not
  known at `fit()`, so the default favors calibration while leaving the
  detector the larger half. Over 10 seeds on seven oddball datasets with
  IsolationForest and LOF at `alpha=0.1`, empty selections fell from 91 to 60
  of 140 runs, mean realized FDR was at most 0.10 in every setting, and power
  rose or held in 12 of 14 settings. Both Pendigits settings lost power, LOF
  most (0.50 to 0.23), since it scores against fewer training rows. The chosen
  size is logged at INFO level. Pass `Split(n_calib=0.1)` to keep the previous
  split; an explicit `n_calib` gives the same split as before.
  `Split().calib_size` is now `None`.
- nonconform no longer overrides a parallelism setting you chose for the
  wrapped detector. `n_jobs`, `n_threads` or `num_workers` is set to `-1` only
  while it is `None` or equal to the default in the detector's constructor, so
  `IsolationForest(n_jobs=2)` keeps two workers, for example inside
  `GridSearchCV`. PyOD detectors default to `n_jobs=1`, which still counts as
  unset.
- An empty `select()` now always logs a warning on `nonconform.fdr` in standard
  mode. When the p-value floor is not the cause, it reports the smallest
  p-value and the threshold a single discovery needed, says whether
  calibration size can be ruled out, asks to check `score_polarity`, and with
  `Split` points to `fpr_bounds()`. With groups, calibration size stays a
  possible cause and `fpr_bounds()` is not suggested. Weighted selections are
  unchanged.
- Weighted FDR selection (`nonconform.fdr`) now uses standard
  `logging.getLogger("nonconform.fdr")` without attaching a `StreamHandler` or
  disabling propagation on the `nonconform` logger. Previously the first
  weighted selection set the package logger to `INFO` with its own handler, so
  the `Weighted FDR Control` progress bar (and later strategy progress bars)
  appeared by default and package warnings bypassed application handlers. The
  progress bar now appears only when `nonconform.fdr` is enabled for `INFO`,
  as described in the logging guide; set
  `logging.getLogger("nonconform").setLevel(logging.INFO)` to restore it.
- `false_discovery_rate()` and `statistical_power()` now accept Python lists
  and consistently return built-in `float`. Inputs of different shapes now
  raise `ValueError` instead of being silently broadcast.
- Weighted FDR selection now validates `seed` like the rest of the package: a
  non-negative integer (NumPy integers included) or `None`. Other seed objects
  that NumPy's `default_rng` accepted, such as `SeedSequence`, now raise
  `TypeError`. Boolean values are now rejected for numeric parameters such as
  `alpha`, `delta`, martingale `epsilon`/`jump` and alarm thresholds.

### Fixed

- `ConditionalEmpirical` with `method="simes"`, `"asymptotic"` or `"mc"` now
  rounds each p-value up to the grid `i / (n_cal + 1)` exactly; `"dkwm"` is
  unchanged. Before, a floating-point floor sent some grid points one step up,
  so the calibrated p-value was higher than the bound requires. That was
  conservative but could miss discoveries: with calibration scores 0 to 1030,
  a test score of 998, Simes and `delta=0.05`, the p-value drops from 0.0512
  to 0.0499 and passes `alpha=0.05`. A raw p-value of 1, which classical tie
  handling gives a test score at or below every calibration score, now always
  maps to 1.0. Simes with `k = 1` (at most 3 calibration points with the
  default `simes_kden=2`) used to map it to `1 - delta / n_cal`, which broke
  the conditional guarantee on every calibration draw. Thanks to Chen-Yang Su
  (@chenyangsu) for the original fix in #86.
- `Probabilistic` now accepts non-`ndarray` calibration/weight inputs, caches
  its evaluated KDE CDF grid across repeated calls on the same calibration set,
  and replaces deprecated `scipy.interpolate.interp1d` with `numpy.interp`.
- `CrossValidation.fit_calibrate()` now deep-copies the detector before fitting
  each fold, preventing in-place mutation of nested estimators such as
  `Pipeline` steps.
- `ExchangeabilityMonitor.from_split_detector()` now rejects group-conditional
  `Split` detectors instead of silently pooling groups into one monitor.
- `SimpleJumperMartingale(jump=1.0).update()` no longer emits a
  `RuntimeWarning` from `log1p(-1.0)`.
- `SklearnWeightEstimator.fit()` and `BootstrapBaggedWeightEstimator.fit()` now
  raise a clear `ValueError` on empty test batches, and bagged weighting no
  longer warns when a base classifier predicts zero weight.
- `ConformalDetector.prepare_weights_for()` now checks DataFrame feature names
  consistently with inference methods.

### Security

- Bumped indirect dependency `filelock` from `4.2.1` to `4.3.0`
  (CVE-2026-144352).

## [2.1.0] - 2026-11-20

### Added

- `ConformalDetector` is now a scikit-learn `BaseEstimator`, so `clone` works
  and it can be the last step of a `Pipeline`, whatever detector it wraps.
  `predict(X)` applies `select(X, alpha=alpha)` to the whole batch and returns
  `-1` for selected anomalies and `1` otherwise; `alpha` is a new constructor
  parameter (default `0.05`), and `predict` leaves `last_result` unchanged.
  `n_features_in_` and `feature_names_in_` are set by `fit()` and
  `calibrate()`.
- `strategy` is optional and defaults to `Split()`. Passing a string such as
  `"split"` or the class `Split` instead of an instance raises a `TypeError`
  that names the fix.
- The detector may be a plain scoring function `f(X) -> scores`, treated as
  already fitted, or an object with only `fit` and `decision_function`. With an
  identity function, precomputed scores can be calibrated and selected.
- `ConformalResult.to_frame()` returns the scores, p-values, and weights as a
  DataFrame that keeps the index of a pandas test batch.
- Column names are checked at inference: a detector fitted on a DataFrame
  rejects renamed or reordered test columns and warns when test data has no
  column names, with scikit-learn's messages. SciPy sparse input raises a
  `TypeError` that suggests `X.toarray()`.

### Changed

- nonconform now supports Python 3.11 (`requires-python = ">=3.11"`). CI tests
  3.11, 3.12 and 3.13.
- The NumPy floor is now 2.0 (was 2.2). The test suite passes on the lowest
  declared versions: NumPy 2.0.0, pandas 2.2.2, SciPy 1.13.1 and
  scikit-learn 1.5.2.
- The SciPy floor is now 1.13.1, the first release built against NumPy 2.
- oddball (in the `data` and `all` extras) requires Python 3.12, so on Python
  3.11 those extras install without it. PyArrow is still installed.
- Omitting `score_polarity` for a detector nonconform does not recognize now
  logs a warning that higher-is-anomalous was assumed. The resolved polarity is
  unchanged.
- "Detector has no random_state parameter" is now logged at debug level instead
  of as a warning, since it fired for every deterministic detector.
- The empty-selection p-value floor warning now also suggests checking
  `score_polarity`, and the error for blocked PyOD detectors names detectors
  that work.
- DataFrames now reach scikit-learn detectors and Pipelines unchanged instead
  of being converted to NumPy, so a `ColumnTransformer` can select columns by
  name. PyOD and custom detectors still receive NumPy arrays.
- `get_params()` now returns the objects passed to the constructor or
  `set_params()`, as scikit-learn requires, instead of detached copies. The
  fitted detector still uses its own copies, so editing a returned object
  changes later clones but not the current detector.
- Shape errors use scikit-learn's wording, for example "X has 2 features, but
  ConformalDetector is expecting 3 features as input."

### Fixed

- A scikit-learn `Pipeline` now takes its score polarity from its final step.
  Before, `make_pipeline(StandardScaler(), IsolationForest())` with
  `score_polarity` omitted was treated as higher-is-anomalous, which silently
  inverted every decision, and `score_polarity="auto"` raised. Pipelines whose
  final step is a blocked batch-adaptive PyOD detector are now rejected too.
- `seed` now reaches every `Pipeline` step that exposes `random_state`, and
  `n_jobs` and `contamination` reach the final step (for example
  `isolationforest__random_state`), so seeded pipeline runs are reproducible.
- `LocalOutlierFactor()` without `novelty=True` now fails at construction with
  a message naming `novelty=True`, instead of an `AttributeError` at scoring.

## [2.0.1] - 2026-11-01

### Changed

- The `pyod` and `all` extras now accept PyOD 3 (`pyod>=2.0.7,<4`) instead of
  pinning `pyod==2.0.7`.
- Package metadata now lists Python 3.14 and declares the `Typing :: Typed`
  classifier; the wheel already ships `py.typed`.

### Fixed

- The declared pandas minimum is now 2.2.2. pandas 2.2.1 requires NumPy below
  2, so it could never be installed alongside the required `numpy>=2.2.0`.

## [2.0.0] - 2026-10-22

### Added

- Added group-conditional (Mondrian) calibration. Pass `groups=` with one label
  per row to `ConformalDetector.fit()` or `calibrate()`, and the test labels to
  `compute_p_values()`, `select()`, or `compute_p_value(group=...)`. Each test
  point is then ranked only among calibration scores from its own group. With
  `Split` or detached calibration and exchangeable data within each group,
  p-values stay valid within each group when the test batch has a different
  group mix than the reference data. `select()` applies BH once to the whole
  batch. `ConformalDetector.calibration_groups` returns the group of each
  calibration score. Supported for unweighted `Split`, detached `Split`,
  `CrossValidation`, and `JackknifeBootstrap` with classical `Empirical`
  p-values; as without groups, `CrossValidation` and `JackknifeBootstrap`
  carry no finite-sample guarantee. Randomized, conditional, and KDE p-values, weighted mode,
  `DerandomizedSplits`, `method="storey"`, FDP and FPR certificates, and
  result-aware e-values reject grouped calibration. Behavior without `groups=`
  is unchanged.
- Added `nonconform.fdr.FPRCertificate` with immutable simultaneous raw-score
  false-positive-rate bounds, target-FPR threshold inversion, and native
  `ConformalDetector.fpr_bounds()` / `ConformalResult.fpr_bounds()` integration
  for unweighted `Split` calibration independently of the p-value estimator.
  A deterministic finite-sample one-sided KS band covers the population inlier
  false-alarm curve with the requested probability over the calibration draw,
  conditional on a scoring map fixed independently of calibration. Coverage
  requires clean, i.i.d. calibration and future inlier scores from the same
  distribution. Returned thresholds preserve NumPy precision
  when compared with lower-precision score arrays.
- Added `nonconform.martingales.MixtureMartingale` for fixed-weight composition
  of independently maintained martingale, harmonic restart, CUSUM, and
  Shiryaev-Roberts evidence, including direct `ExchangeabilityMonitor` support.
  Existing `SimpleMixtureMartingale` behavior is unchanged.
- Added `DerandomizedSplits` for repeated split-conformal e-value selection
  through `ConformalDetector.fit()` and `select()`, with automatic randomized
  tie handling and defensive diagnostics in `last_selection_result`. Existing
  strategies and standalone e-value functions retain their behavior.
- Added result-aware derandomized conformal e-value selection through
  `nonconform.fdr.select_conformal_e_values`, plus low-level e-value and e-BH
  primitives. For unmodified result snapshots, the workflow verifies
  split-conformal provenance and exact test batch identity, rejects score ties
  by default, and supports reproducible randomized tie-breaking through `tie_seed`.
- Added `method="storey"` to `ConformalDetector.select()` for Storey's adaptive
  BH, which estimates the null proportion as
  `(1 + #{p >= lambda}) / (m (1 - lambda))` with `lambda` on the classical
  p-value grid at or just above 1/2, and applies BH at `alpha` divided by that
  estimate. For classical `Empirical` p-values from `Split` or detached
  calibration with exchangeable, continuous scores, it controls FDR at `alpha`.
  It requires unweighted classical `Empirical` or `ConditionalEmpirical`
  p-values and rejects randomized, KDE-based, weighted, and `DerandomizedSplits`
  selection. The default `method="bh"` is unchanged.
- Added `ConformalResult.adjusted_p_values(method="bh" | "storey")` for native
  unweighted p-value snapshots. Thresholding the adjusted values at `alpha`
  reproduces the corresponding `select()` mask.
- `select()` now logs a warning on the `nonconform.fdr` logger when a standard
  selection of classical `Empirical` p-values is empty and the p-value floor
  `1 / (n_calibration + 1)` exceeds the first step-up threshold, so a single
  anomaly could not have been discovered. The warning states the calibration
  size needed. Selections are unchanged.

### Changed

- The `fdr` and `all` extras now require `online-fdr>=1.0.0`, matching the
  documented `online_fdr.p_values` API.

- **Breaking: FDP certification API replacement.** Use
  `ConformalDetector.fdp_bounds(x, ...)`, `ConformalResult.fdp_bounds(...)`, or
  `nonconform.fdr.FDPCertificate.from_p_values(...)`. Certificates are immutable
  and prepare threshold queries once. Move `thresholds=` from construction to
  `to_frame(thresholds=...)` or `bound_at(...)`; omit inapplicable method options.
  Native entry points expose only `confidence` and use the default boosted
  Monte Carlo THC envelope; advanced settings belong to the expert factory.
  Berk-Jones numerical tolerance is internal. Monte Carlo confidence covers
  data and independent envelope sampling jointly, not every fixed seed or
  realized envelope; settings must be chosen before inspecting bounds.
  Native entry points require unmodified native empirical Split/detached,
  unweighted snapshots. External p-values use the explicit expert factory.
  Version 2.0.0 is a major release because it replaces the
  released FDP helpers without compatibility aliases. See the
  [FDP migration guide](docs/source/user_guide/fdr_control.md#migration-from-the-previous-fdp-api)
  for the replacement entry points and query options.
- Failed fits and supported detached calibration attempts now leave every
  strategy unfitted, with results and prepared weights cleared. Fit or calibrate
  again before requesting evidence. Rejected `set_params` updates preserve the
  existing configuration and calibration; constructor snapshots returned by
  `get_params` are detached copies.
  Recreate and refit detector objects serialized with 1.x, whose internal fitted
  state uses the previous layout.
- Validate non-negative integer seeds and two-dimensional batches consistently;
  scoring requires the fitted feature count and one score per input row.

### Removed

- Removed `FDPBoundResult`, `conformal_fdp_upper_bound`, and
  `conformal_fdp_upper_bound_from_result` without compatibility aliases.

### Fixed

- Nested parameter updates no longer mutate stored clone parameters before
  validation, and rejected updates no longer mix old calibration with a new
  configuration.
- Prepared weight batches own their arrays, so external estimator refits cannot
  replace weights for the recorded batch. Failed weight preparation invalidates
  earlier prepared weights. Frozen bootstrap weighting shares the detector's
  value-based batch identity, including independently allocated object arrays.
- Array-conversion decorators preserve public method signatures for typed
  consumers instead of erasing arguments and return values to `Any`.
- FPR certificates now support copying and pickle roundtrips while retaining
  the prepared KS band and immutable evidence. Default diagnostics and target
  inversion share a complete decision grid, including thresholds above tied
  calibration scores and the empty rule at positive infinity. Its FPR bound
  is now exactly zero instead of the KS margin; finite-threshold bounds and
  the statistical assumptions are unchanged.
- FDP higher-criticism shape parameters now reject `beta > 1`, outside the
  range supported by the jump-point statistic calculation. Berk-Jones
  inversion now returns conservative lower endpoints, includes p-values equal
  to those endpoints, handles unreachable lower roots, and terminates when
  floating-point bisection stalls. Previously,
  accepted expert settings could understate FDP bounds or hang construction;
  Berk-Jones bounds can increase to preserve coverage.
- HC certificates with a positive infinite Monte Carlo cutoff now use a
  conservative unit ECDF envelope instead of producing endpoint `NaN`s:
  nonempty selections have FDP bound 1, empty selections have bound 0.
  Sampling, the quantile convention, and finite-cutoff formulas are unchanged.

## [1.1.1] - 2026-08-19

### Changed

- Classical weighted empirical p-values include calibration mass tied with
  the test score, aligning deterministic weighted and unweighted empirical
  p-values for discrete scores.
- Seeded randomized WCS pruning uses a dedicated deterministic random stream
  instead of replaying the empirical p-value stream.

## [1.1.0] - 2026-08-11

### Added

- Added `nonconform.monitoring` with `SequentialRankConformalizer`,
  `ExchangeabilityMonitor`, and `MonitorState` for frozen-score sequential
  conformal ranks and end-to-end exchangeability monitoring with privately
  owned sequential state and atomic reference priming.
- Added `ExchangeabilityMonitor.from_split_detector(...)` as an additive bridge
  from existing fitted, unweighted `Split` detectors without changing their
  fixed-calibration p-value behavior.
- Added stepwise `e_value` and `log_e_value` fields to `MartingaleState`.

## [1.0.2] - 2026-08-01

### Added

- Added `ConformalDetector.compute_p_value` for explicit single-observation
  p-value computation in standard conformal streaming workflows.
- Added post-hoc FDP upper bounds for unweighted conformal p-values via
  `nonconform.fdr.conformal_fdp_upper_bound`, including certified precision
  lower bounds and envelope methods `mc_thc`, `mc_hc`, `mc_ks`, `ks`, and
  `mc_bj`.
### Changed

- Restricted cached-result FDP certificates to known supported empirical split
  conformal scopes.

## [1.0.1] - 2026-05-20

### Security

- Bumped indirect dependency `idna` from `3.10` to `3.15`.
- Bumped indirect dependency `pymdown-extensions` from `10.16.1` to `10.21.3`.

[Unreleased]: https://github.com/OliverHennhoefer/nonconform/compare/v2.3.0...HEAD
[2.3.0]: https://github.com/OliverHennhoefer/nonconform/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/OliverHennhoefer/nonconform/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/OliverHennhoefer/nonconform/compare/v2.0.1...v2.1.0
[2.0.1]: https://github.com/OliverHennhoefer/nonconform/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/OliverHennhoefer/nonconform/compare/b8aefdc39fe5116151e9142e94dcb30c99dfd794...v2.0.0
[1.1.1]: https://github.com/OliverHennhoefer/nonconform/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/OliverHennhoefer/nonconform/compare/v1.0.2...v1.1.0
[1.0.2]: https://github.com/OliverHennhoefer/nonconform/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/OliverHennhoefer/nonconform/compare/v1.0.0...v1.0.1
