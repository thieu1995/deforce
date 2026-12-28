Development and testing
=======================

Set up a local checkout
-----------------------

Use Python 3.12 to run the tests and build these docs in the same environment.
The library itself supports Python 3.8 and newer.

.. code-block:: sh

   git clone https://github.com/thieu1995/deforce.git
   cd deforce
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -e ".[dev]"

On Windows PowerShell, activate the environment with
``.venv\Scripts\Activate.ps1`` instead of ``source .venv/bin/activate``.
Run the following commands from the repository root.

Run examples and tests
----------------------

Try a regression example and a classification search individually.

.. code-block:: sh

   python examples/exam_dfo_cfn_regression.py
   python examples/tuner/exam_dfo_tune_cfn_multi_class_classification.py

The full test suite runs the standalone examples and the Python snippets
from the README. To run just those checks, use ``python -m pytest tests/test_examples.py``.

.. code-block:: sh

   python -m pytest --cov=deforce
   ruff check deforce tests examples setup.py docs/source/conf.py docs/check_links.py
   ruff format --check deforce tests examples setup.py docs/source/conf.py docs/check_links.py

Build and check the documentation
---------------------------------

.. code-block:: sh

   python -m pip install -r docs/requirements.txt
   sphinx-build -W --keep-going -b html docs/source docs/build/html
   python docs/check_links.py

Open ``docs/build/html/index.html`` to preview the site. The link checker
validates internal pages, anchors and static assets in the generated HTML.
