Models
======

PyTorch training
----------------

.. autoclass:: deforce.model.gd_cfn.CfnRegressor

   .. automethod:: fit

   .. automethod:: predict

   .. automethod:: score

   .. automethod:: scores

   .. automethod:: evaluate

   .. automethod:: save_model

   .. automethod:: load_model

.. autoclass:: deforce.model.gd_cfn.CfnClassifier

   .. automethod:: fit

   .. automethod:: predict

   .. automethod:: predict_proba

   .. automethod:: score

   .. automethod:: scores

   .. automethod:: evaluate

Derivative-free training
------------------------

.. autoclass:: deforce.model.dfo_cfn.DfoCfnRegressor

   .. automethod:: fit

   .. automethod:: predict

   .. automethod:: score

   .. automethod:: scores

   .. automethod:: evaluate

.. autoclass:: deforce.model.dfo_cfn.DfoCfnClassifier

   .. automethod:: fit

   .. automethod:: predict

   .. automethod:: predict_proba

   .. automethod:: score

   .. automethod:: scores

   .. automethod:: evaluate

Hyperparameter search
---------------------

.. autoclass:: deforce.model.dfo_tune_cfn.DfoTuneCfn
   :members: fit, predict, predict_proba, score, scores, evaluate, save_convergence
   :undoc-members:

Networks
--------

.. autoclass:: deforce.model.base_cfn_numpy.CfnNumpy
   :members: forward, get_weights, set_weights, get_weights_size, update_weights_from_solution
   :undoc-members:

.. autoclass:: deforce.model.base_cfn_torch.CfnTorch
   :members: forward
