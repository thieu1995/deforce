Data and metrics
================

.. autoclass:: deforce.Data
   :members: split_train_test, set_train_test, scale, encode_label
   :undoc-members:

.. autoclass:: deforce.DataTransformer
   :members: fit, transform, inverse_transform
   :undoc-members:

.. automodule:: deforce.toolkit.metrics
   :members:

.. automodule:: deforce.toolkit.preprocessor
   :members: LabelEncoder, TimeSeriesDifferencer, FeatureEngineering
   :undoc-members:

.. automodule:: deforce.toolkit.scalers
   :members: BoxCoxScaler, YeoJohnsonScaler, SinhArcSinhScaler
   :undoc-members:
