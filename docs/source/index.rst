deforce |release|
=================

Build a cascade forward neural network for regression or classification.
Start with one hidden layer, add more layers, or let MEALPY search over candidate networks.
The estimators implement the scikit-learn interface.

.. list-table::
   :header-rows: 1
   :widths: 32 34 34

   * - Training
     - Regression
     - Classification
   * - PyTorch gradients
     - :class:`deforce.CfnRegressor`
     - :class:`deforce.CfnClassifier`
   * - MEALPY weight search
     - :class:`deforce.DfoCfnRegressor`
     - :class:`deforce.DfoCfnClassifier`
   * - Hyperparameter search
     - :class:`deforce.DfoTuneCfn`
     - :class:`deforce.DfoTuneCfn`

.. toctree::
   :maxdepth: 2

   pages/quick_start
   pages/tuning
   pages/deforce
   pages/support

:ref:`genindex` · :ref:`search`
