---
description: "Compatibility policy for nonconform 2.x public APIs, exports, documentation, and statistical validity claims."
---

# API Stability

nonconform 2.x treats public API stability as a release constraint. Version
2.0.0 replaced the 1.x FDP helpers; the
[FDP migration guide](../user_guide/fdr_control.md#migration-from-the-previous-fdp-api)
maps the old calls to the new ones.

## Stable Public Surface

The compatibility contract is defined by:

- `nonconform.__all__`, the intentionally small root import surface.
- `__all__` in public modules such as `nonconform.detector`,
  `nonconform.calibration`, `nonconform.scoring`, `nonconform.resampling`,
  `nonconform.weighting`, `nonconform.fdr`, `nonconform.diagnostics`,
  `nonconform.metrics`, `nonconform.martingales`, `nonconform.monitoring`,
  `nonconform.structures`, `nonconform.adapters`, and `nonconform.enums`.
- Public constructor parameters, public methods and properties, dataclass
  fields, enum members, and documented string literal values.

Internal implementation symbols are private details and are
not covered by the compatibility contract.

## Change Policy

Patch and minor releases should preserve documented public behavior. Prefer
additive APIs over changing or removing existing public symbols.

Breaking public API changes require a major-version release plan, release notes,
and documentation updates. Statistical-core behavior changes require explicit
before/after rationale because they can change validity claims even when the
Python signature is unchanged.

## Score Polarity Defaults

If `score_polarity` is omitted, the default policy, unchanged since 1.0, is:

- known scikit-learn normality-scoring detectors use `"higher_is_normal"`;
- PyOD detectors use `"higher_is_anomalous"`;
- custom detectors outside recognized families use `"higher_is_anomalous"`.

Use `score_polarity="auto"` when strict detector-family validation is desired;
it raises for custom detectors outside recognized PyOD and known scikit-learn
families.

## Candidates for the Next Major Version

These changes would simplify the API but break 2.x code, so they wait for a
future major release:

- Store constructor parameters as passed and validate them in `fit()`, as
  scikit-learn recommends, instead of validating on construction and in a
  transactional `set_params()`.
- Return lower `score_samples()` values for more anomalous rows, matching
  scikit-learn.
- Pass DataFrames unchanged to every detector, not only scikit-learn ones.
- Drop the pickle compatibility handling for detectors saved by older 2.x
  releases.
