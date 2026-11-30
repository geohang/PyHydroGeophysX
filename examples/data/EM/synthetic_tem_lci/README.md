# Synthetic LM+HM line for LCI testing

This deterministic example is a nine-station TEM line stored in the same
SQLite project layout accepted by the TEMcompany/TEM2Go data reader.

- `project.db`: noisy LM+HM observations, in-use flags, survey geometry, and
  inversion defaults.
- `truth_model.csv`: the known eight-layer resistivity model in a
  human-readable form.
- `truth_model.npy`: the same truth array with shape `(9, 8)`.

The stations are spaced 10 m apart. Resistivity increases smoothly from left
to right, while a fixed depth-dependent multiplier gives vertical structure.
LM has 7 gates, HM has 11 gates, and deterministic Gaussian relative noise is
3% (`seed=20260730`).

## Studio quick test

In **EM Processing**, select the `TEMcompany / TEM2Go` data format, click
**Load data...**, and choose this folder. Keep `LM+HM`, then run the line
inversion. The embedded settings use eight layers, a 40 ohm-m start model, and
same-line L2 lateral smoothness of 1.3.

The example is also available to AQUAH as `synthetic_tem_lci`.

Loaded with **Use example** (or `use_example_data` in AQUAH), which selects the
Generic preset and keeps these embedded settings with six iterations, the
LM+HM LCI result measured against `truth_model.csv` on 29 October 2026 has a
log10 model RMSE of 0.12 and a log10 model correlation of 0.995 (global
chi-squared 1.1). Loaded with **Load data...**, the page applies its Ground TEM
preset instead, and the same measurement gives 0.17 and 0.95. Small changes can
occur when numerical dependencies change.

Generated with seed 20260730 by a script that is not part of the repository;
this is synthetic data released with PyHydroGeophysX under the repository
license.
