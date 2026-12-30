===============
Installing msca
===============

Python version
--------------

The package :code:`msca` is written in Python
and requires Python 3.11 or later.

Install msca
----------------

The package is distributed at
`PyPI <https://pypi.org/project/msca/>`_.
To install the package:

.. code::

   pip install msca

It depends on numpy, scipy, pandas, pydantic and scikit-learn, which are
installed with it.

For developers
--------------

For developers, you can clone the repository and install the package in the
development mode, with the tools for the tests and the documentation.

.. code::

    git clone https://github.com/ihmeuw-msca/msca.git
    cd msca
    pip install -e ".[test,docs]"

Or with `uv <https://docs.astral.sh/uv/>`_:

.. code::

    uv venv
    uv pip install -e ".[test,docs]"

The tests are run with pytest, and the code is checked and formatted with
`ruff <https://docs.astral.sh/ruff/>`_.

.. code::

    pytest tests
    ruff check src tests docs
    ruff format src tests docs

To build the documentation of the current version:

.. code::

    cd docs
    make html
