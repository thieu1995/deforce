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
     - :class:`~deforce.model.gd_cfn.CfnRegressor`
     - :class:`~deforce.model.gd_cfn.CfnClassifier`
   * - MEALPY weight search
     - :class:`~deforce.model.dfo_cfn.DfoCfnRegressor`
     - :class:`~deforce.model.dfo_cfn.DfoCfnClassifier`
   * - Hyperparameter search
     - :class:`~deforce.model.dfo_tune_cfn.DfoTuneCfn`
     - :class:`~deforce.model.dfo_tune_cfn.DfoTuneCfn`

.. toctree::
   :maxdepth: 2

   pages/quick_start
   pages/tuning
   pages/deforce
   pages/support
   pages/development

:ref:`genindex` · :ref:`search`
