===========
Quick start
===========

One short example for each part of the package.

Matrices
--------

:py:func:`~msca.linalg.matrix.asmatrix` converts a numpy array or a scipy
sparse matrix or array to a :py:class:`~msca.linalg.matrix.Matrix`, which has
the same methods for dense and sparse data.

.. code-block:: python

    import numpy as np
    from scipy.sparse import csc_array

    from msca.linalg import asmatrix

    dense = asmatrix(np.array([[2.0, 0.0], [0.0, 4.0]]))
    sparse = asmatrix(csc_array(np.array([[2.0, 0.0], [0.0, 4.0]])))

    dense.dot(np.ones(2))     # [2.0, 4.0]
    sparse.dot(np.ones(2))    # [2.0, 4.0]
    dense.solve(np.ones(2))   # [0.5, 0.25]
    sparse.solve(np.ones(2))  # [0.5, 0.25]

Solvers
-------

The solvers minimize a function given its value, gradient and hessian. The
hessian function returns a :py:class:`~msca.linalg.matrix.Matrix`.

.. code-block:: python

    import numpy as np

    from msca.linalg import asmatrix
    from msca.optim import IPSolver, NTCGSolver, NTSolver

    A = np.diag([1.0, 2.0, 3.0])
    b = np.array([1.0, -1.0, 0.5])


    def fun(x):
        return 0.5 * x @ A @ x - b @ x


    def grad(x):
        return A @ x - b


    def hess(x):
        return asmatrix(A)


    # Newton's method, the linear system is solved directly
    result = NTSolver(fun, grad, hess).minimize(x0=np.zeros(3))
    result.x  # [1.0, -0.5, 0.167]

    # Newton's method, the linear system is solved with conjugate gradient
    solver = NTCGSolver(fun, grad, hess)
    result = solver.minimize(x0=np.zeros(3), precon_builder="lbfgs")
    result.x  # [1.0, -0.5, 0.167]

    # interior point method for the constraints cmat.dot(x) <= cvec
    solver = IPSolver(
        fun, grad, hess, cmat=asmatrix(np.eye(3)), cvec=np.full(3, 0.2)
    )
    result = solver.minimize(x0=np.zeros(3))
    result.x  # [0.2, -0.5, 0.167]

The result also has :code:`success`, :code:`niter` and the value and the
gradient at the solution.

Projection onto the capped simplex
----------------------------------

:py:func:`~msca.optim.prox.proj_capped_simplex` projects a vector onto the
set of vectors between 0 and 1 that sum to :code:`s`.

.. code-block:: python

    import numpy as np

    from msca.optim.prox import proj_capped_simplex

    proj_capped_simplex(np.array([0.9, 0.5, 0.1]), s=1.0)  # [0.7, 0.3, 0.0]

Integration weights
-------------------

:py:func:`~msca.integrate.build_integration_weights` maps intervals onto the
cells of a grid. The weight of a cell is the length of its overlap with the
interval, and the result is in the sparse coordinate form.

.. code-block:: python

    import numpy as np
    from scipy.sparse import coo_array

    from msca.integrate import build_integration_weights

    # intervals [0.8, 2.2] and [1.2, 1.8] on the grid 0, 1, 2, 3
    val, (row, col) = build_integration_weights(
        lb=np.array([0.8, 1.2]),
        ub=np.array([2.2, 1.8]),
        grid_points=np.array([0.0, 1.0, 2.0, 3.0]),
    )
    coo_array((val, (row, col)), shape=(2, 3)).toarray()
    # [[0.2, 1.0, 0.2],
    #  [0.0, 0.6, 0.0]]

Link functions
--------------

The functions in :py:mod:`msca.c2fun` are called with an :code:`order` for
the derivative, and have an inverse.

.. code-block:: python

    from msca.c2fun import c2fun_dict

    logit = c2fun_dict["logit"]
    logit(0.5)           # 0.0
    logit(0.5, order=1)  # 4.0, the first derivative
    logit.inv(0.0)       # 0.5

Metrics
-------

:py:class:`~msca.metrics.Metric` evaluates a weighted error metric from the
columns of a data frame, for all rows or by group.

.. code-block:: python

    import pandas as pd

    from msca.metrics import Metric

    df = pd.DataFrame(
        {"obs": [1.0, 2.0, 3.0], "pred": [1.1, 1.9, 3.2], "w": [1.0, 1.0, 2.0]}
    )
    Metric("root_mean_squared_error").eval(df, "obs", "pred", "w")  # 0.158

Unique sequences
----------------

:py:class:`~msca.collections.UniqueSeq` keeps the first appearance of each
item, and has set operators that keep the order.

.. code-block:: python

    from msca.collections import UniqueSeq

    a = UniqueSeq([3, 1, 3, 2])  # UniqueSeq((3, 1, 2))
    a | UniqueSeq([4, 1])        # UniqueSeq((3, 1, 2, 4))
    a & UniqueSeq([2, 3])        # UniqueSeq((3, 2))
