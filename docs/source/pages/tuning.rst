Validation and reproducibility
==============================

Hold out test data first
------------------------

Use the test set once, after selecting the model. The following example searches
over one, two or three hidden layers and evaluates each choice on the same folds.

.. literalinclude:: ../../../examples/tuner/exam_dfo_tune_cfn_multi_class_classification.py
   :language: python

With integer ``cv``, classification uses shuffled stratified folds and regression
uses shuffled K-fold. Each class must have at least ``cv`` samples. For grouped
observations use ``cv=GroupKFold(3)`` and pass ``groups`` to ``fit``.
For ordered observations use a suitable splitter such as ``TimeSeriesSplit``.

Each candidate starts with a new estimator per fold. Supply an unfitted transformer
in ``model_params`` so that each fit estimates its own scaling parameters.
The tuner averages scores over outputs and folds. It minimizes errors such as
``CEL`` or ``RMSE`` and maximizes scores such as ``AS`` or ``R2``.
The best validation score is available as ``best_score_``.
The final estimator uses the selected settings and all rows passed as ``X, y``.

Explicit validation data
------------------------

Passing ``validation_data=(X_val, y_val)`` replaces cross-validation.
Keep the training, validation and test samples disjoint. Only the training
pair is used to refit the selected estimator.

.. literalinclude:: ../../../examples/tuner/exam_dfo_tune_cfn_binary_classification.py
   :language: python

Seeds and workers
-----------------

Set ``seed`` to an integer from 0 through 4294967295. The same seed controls
MEALPY, the default splits and final refit. Each fold gets its own derived
seed, reused across candidates. Inspect ``cv_splits_`` and ``fold_seeds_``
to reproduce a validation run. Seed the initial test split separately.

The tuner copies custom splitters before use. A randomized splitter with
``random_state=None`` inherits the search seed unless shuffling is disabled.
Cloned scikit-learn transformers with unset ``random_state`` parameters inherit
the current model's seed, including inside pipelines. Explicit random states
are preserved. Seed any randomness outside these interfaces separately.
Custom splitters must yield disjoint, nonempty training and validation sets
using zero-based indices or boolean masks of the full sample length.

The PyTorch estimators use a fit-local CPU generator for initialization,
shuffling and randomized ReLU. The NumPy backend uses its mean slope.
Use the same data order, optimizer, mode, versions and hardware to compare
runs. Exact equality across platforms or third-party optimizers is not guaranteed.

.. list-table::
   :header-rows: 1

   * - MEALPY mode
     - Scheduling
   * - ``single``
     - Sequential. Earlier updates may affect later candidates.
   * - ``swarm``
     - Sequential population evaluation, useful for comparing parallel runs.
   * - ``thread``
     - Candidates run in threads with independent models.
   * - ``process``
     - Candidates run in separate processes. Objects must be picklable.

Use ``n_workers`` only for parallel modes and choose a parallelizable optimizer.
Folds within a candidate run sequentially. Protect process entry points with
``if __name__ == "__main__":`` and consider setting ``OMP_NUM_THREADS=1``
to avoid using too many CPU threads per worker.

Grid search
-----------

This example fits both feature and target scalers inside each split and uses
negative MSE so a larger validation score corresponds to a smaller error.

.. literalinclude:: ../../../examples/exam_gd_cfn_regression_gridsearch.py
   :language: python
