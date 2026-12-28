Installation and training
=========================

Install the `published package <https://pypi.org/project/deforce/>`_ with
``python -m pip install deforce==1.1.0``. To work on the source and run the
examples, install an editable checkout of the same version.

.. code-block:: sh

   git clone --branch v1.1.0 https://github.com/thieu1995/deforce.git
   cd deforce
   python -m pip install -e ".[dev]"

Python 3.8 or newer is required. Install a PyTorch build compatible with your
Python version and operating system. The package requires MEALPY 3.1.0 or
newer and PerMetrics 2.2.0 or newer.

Choose a cascade
----------------

A cascade preserves every previous feature vector. For example, with four
input features and ``hidden_size=(12, 6)``, the first layer receives four
features, the second receives 16 and the output receives 22.

.. code-block:: text

   h1 = tanh(linear_1(X))
   h2 = relu(linear_2(concat(X, h1)))
   y  = output(linear_3(concat(X, h1, h2)))

Pass ``hidden_size=12`` to keep one hidden layer. Specify one activation name
for all layers or pass a sequence of the same length as ``hidden_size``.
Each layer has its own weights. The wider input to each successive layer also
increases the number of parameters that a derivative-free optimizer searches.

Train with PyTorch
------------------

.. literalinclude:: ../../../examples/exam_gd_cfn_multi_class_classification.py
   :language: python

Use ``MSE``, ``MAE`` or ``Huber`` for regression. The default output is linear.
Set ``act2_name="sigmoid"`` only when a bounded regression response is appropriate.
Single-output regression returns a matrix of shape ``(n_samples, 1)``.

For classification, ``CEL`` consumes logits and ``NLLL`` consumes log probabilities.
The binary losses ``BCEL`` and ``BCELL`` use a single score. The latter applies
the sigmoid inside the loss. Predict probabilities with ``predict_proba(X)``.
The columns follow ``classes_``, including when labels are strings.

Classifiers normalize each row across classes. The default ``softmax``, the
logit setting ``none`` and ``log_softmax`` use the same class probabilities.
For two classes, ``sigmoid`` uses the logistic link. For more classes it
normalizes sigmoid scores across the row. Other supported activations transform
the scores before the probability link.

Train with MEALPY
-----------------

.. literalinclude:: ../../../examples/exam_dfo_cfn_regression.py
   :language: python

Specify a MEALPY class name such as ``OriginalWOA`` or pass an optimizer instance.
The fitted copy is available at ``optimizer_``. Set ``lb`` and ``ub`` in ``fit``
to scalar bounds or vectors with one entry per weight and bias. For several
outputs, the default objective averages the per-output errors. For two targets,
``obj_weights=[0.8, 0.2]`` gives the first four times as much influence.

Evaluate and save
-----------------

Use ``score(X, y)`` for R² or accuracy. Specify ``method="RMSE"`` for an error
in target units. ``scores`` accepts a sequence of metric names or a dictionary
of options such as ``{"F1S": {"average": "weighted"}, "TKAS": {"k": 2}}``.
Multiclass precision, recall and F-scores use macro averaging by default.
To evaluate precomputed predictions with ``evaluate``, provide the full class
probability matrix for AUC, log loss or calibration metrics.

Inspect ``SUPPORTED_REG_METRICS`` and ``SUPPORTED_CLS_METRICS`` for the installed
optimization directions. With PerMetrics 2.2.0 these include 55 regression
and 28 classification names, including aliases. Some metrics have data
requirements. For example, AUC requires the relevant classes in validation,
and adjusted R² requires more observations than features plus one.

Use ``save_training_loss``, ``save_y_predicted`` and ``save_evaluation_metrics``
to export CSV files. ``save_model`` and ``load_model`` use pickle. Only load
trusted files in a compatible environment. MEALPY problem objects can include
training data, so handle saved models accordingly.
