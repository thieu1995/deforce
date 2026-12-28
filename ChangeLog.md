# Change log

## 🚀 1.1.0 · 2026-12-28

Build a deep cascade with `hidden_size=(32, 16, 8)`, choose an activation per layer
and tune the architecture on repeatable validation folds. The PyTorch estimators
now train without skorch.

**Upgrading from 1.0.0?** Check the regression output and scoring defaults below
before comparing results with an earlier run.

### 🧠 Networks and training

- All four estimators accept one hidden width or a sequence such as `(32, 16, 8)`.
  Each layer receives the input and every preceding hidden output. A scalar
  `act1_name` is shared or a sequence selects one activation for each layer.
- Replace skorch with a native CPU training loop using PyTorch modules, minibatches,
  closures for LBFGS, epoch loss tracking and optional estimator-local preprocessing.
  The NumPy backend supports the same cascade layout and flat weight vectors for MEALPY.
- Fix softmax normalization across samples, use logits for cross entropy, and supply log
  probabilities to negative log likelihood. Add single-logit binary losses and Huber regression.
- Preserve original labels and expose `classes_` and `predict_proba`. Binary and multiclass
  probabilities use one column per class. Single-sample predictions keep their sample axis.
- Use an independent MEALPY optimizer on every fit. Resolve optimizer classes through
  the MEALPY 3.1 registry and support overrides on supplied optimizer instances.
- Fix single-value NumPy bounds, validate per-parameter bounds, and apply objective
  weights to multi-output regression. Evaluate candidate weights without mutating a shared network.
- Stabilize sigmoid, softplus, softmin, ELU variants and Mish for large inputs. Correct
  hard shrinkage and make NumPy randomized ReLU deterministic during evaluation.
  Align GELU, SELU, hard sigmoid and the initial PReLU slope across backends.
- Preserve the model's training dtype when the host changes PyTorch's default dtype.
  A failed classifier refit can no longer pair old weights with a new label mapping.

### 🎯 Reproducibility and model selection

- Recreate the PyTorch generator on each fit. Initialization, randomized ReLU and
  minibatch shuffling consume the estimator's stream. Integer seed zero is valid.
  Repeated LBFGS closure calls use the same randomized slopes within each step.
- Reuse the same shuffled CV splits for all candidates. Classification uses stratification
  and regression uses K-fold. Custom splitters support grouped or ordered samples.
- Derive distinct seeds for folds and create a fresh estimator for every candidate and fold.
  Clone and fit the feature transformer on training rows inside each fold.
- Seed unset random states on copied splitters and cloned transformers, including
  nested pipeline steps. Preserve explicit seeds and isolate in-place transformations
  from the caller's data.
- Validate boolean fold masks, index ranges, class coverage and group separation.
  Reject negative indices that could silently select a validation row for training.
- Accept explicit `validation_data` in place of cross-validation. Refit on the given
  training pair only. Keep the final test set outside the search.
- Expose `model_params` for fixed training options, `cv_splits_`, `fold_seeds_`,
  `best_score_`, `best_params_` and `best_estimator_`. Retain the original
  `best_params` and `best_estimator` aliases.
- Support MEALPY `single`, `swarm`, `thread` and `process` scheduling. Parallel modes
  evaluate candidates independently. Sequential `single` can follow a different search
  trajectory from population-based `swarm`, `thread` and `process`.

### 📊 Metrics and data

- Read optimization directions from PerMetrics 2.2.0. Expose 55 regression and
  28 classification objective names including aliases. Keep per-sample regression
  errors and metrics without a direction available for evaluation only.
- Route labels and probabilities to the appropriate metrics. Support balanced accuracy,
  average precision, top-k accuracy, calibration errors, WAPE and the ROC-AUC alias.
  Use macro averaging for multiclass precision, recall and F-scores. Pass feature
  dimensions to adjusted R² and residual standard error.
- Reject incomplete lists of parameter bounds and non-integral widths. Accept NumPy integer values.
- Support per-metric keyword options and export multi-output predictions as separate CSV columns.
- Fix Yeo–Johnson transformation and inversion, estimate powers independently per feature,
  validate scaler parameter lengths and preserve input shapes for single samples.
  `Data.split_train_test(inplace=False)` now leaves stored splits unchanged.

### 👩‍💻 Migration from 1.0.0

- Requires Python 3.8+, MEALPY 3.1.0+, PerMetrics 2.2.0+, NumPy 1.24.4+ and SciPy 1.10.1+.
  PyTorch 2.0+ and scikit-learn 1.2+ remain required.
- Existing one-layer configurations still work. The default regression output is now
  linear. Set `act2_name="sigmoid"` for the previous bounded output. Classifiers default
  to softmax. For multiclass sigmoid, probabilities are normalized across the row.
- Regression `score(X, y)` now returns mean R² so scikit-learn searches maximize a
  higher-is-better metric. Request `method="RMSE"` explicitly to obtain the old error measure.
- Pass learning rate and optimizer settings through `optimizer_paras`. The estimator
  trains on every row supplied to `fit`. Remove skorch-specific callbacks and keyword
  arguments. Supported classifier losses are `NLLL`, `CEL`, `BCEL` and `BCELL`.
- `network` and `network_` now expose the native module. Call prediction methods on
  the estimator. Access the fitted MEALPY optimizer through `optimizer_`.
  Retrain serialized skorch models before using the new implementation.
- Use `SequenceVar` to search different network depths and `CategoricalVar` for mixed
  categories when migrating MEALPY search spaces.

### 🧪 Delivery and documentation

- Run tests and all 17 standalone examples on Python 3.8 through 3.15 in CI.
  Verify formatting, strict Sphinx builds, internal links, package metadata and wheel imports.
  Publish distributions only on a published GitHub release after checks pass.
- Refresh the README, badges, citation metadata, API reference, Read the Docs configuration,
  architecture examples and migration guidance. Replace outdated installation commands.
- Add regression tests for seed isolation, sequential and parallel searches, split integrity,
  class probabilities, scaling, serialization, sklearn cloning and matching network outputs.
  Check all direct paths in a three-hidden-layer cascade against an independent calculation,
  including the PyTorch input gradient.

## 1.0.0

- Add `DfoTuneCfn` for tuning traditional CFN models.
- Remove the metrics decimal parameter, add the publishing workflow and documentation site,
  and provide the Zenodo DOI and citation metadata.

## 0.1.0

- Introduce `CfnRegressor`, `CfnClassifier`, `DfoCfnRegressor` and `DfoCfnClassifier`.
- Add examples, tests, project policies and packaging files.
