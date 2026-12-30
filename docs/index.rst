msca
====

:code:`msca`, mathematical sciences and computational algorithms, is the
shared numerical toolbox of the MSCA modeling packages, such as
`spxmod <https://github.com/ihmeuw-msca/spxmod>`_ and
`kreg <https://github.com/ihmeuw-msca/kreg>`_. It has no model of its own; it
provides the pieces the models are built on:

* :py:mod:`msca.linalg`, matrix classes with one interface for dense and
  sparse matrices.
* :py:mod:`msca.optim`, Newton, Newton-CG and interior point solvers, and the
  projection onto the capped simplex.
* :py:mod:`msca.integrate`, sparse integration weights that map intervals
  onto a grid.
* :py:mod:`msca.c2fun`, link functions with first and second derivatives and
  inverses.
* :py:mod:`msca.metrics`, weighted error metrics and skill scores over a data
  frame.
* :py:mod:`msca.modeling`, effective sample size for cause-specific death
  rates.
* :py:mod:`msca.collections`, an immutable sequence of unique items.

To get started, see the user's guide. The full reference is in the interface
reference.

User's guide
------------

.. toctree::
   :maxdepth: 2

   installation
   quickstart


Interface reference
-------------------

.. toctree::
   :maxdepth: 2

   api_reference/index
