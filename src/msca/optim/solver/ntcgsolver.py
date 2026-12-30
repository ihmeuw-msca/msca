from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator, cg

from msca.linalg.matrix import Matrix
from msca.optim.line_search import line_search_map
from msca.optim.precon import precon_builder_map
from msca.optim.solver.base import Solver


@dataclass
class NTCGResult:
    """Newton CG's solver result.

    Parameters
    ----------
    x
        The solution of the optimization.
    success
        Whether or not the optimizer exited successfully.
    fun
        The objective function value.
    grad
        Gradient of the objective function.
    hess
        Hessian of the objective function.
    niter
        Number of iterations.

    """

    x: NDArray
    success: bool
    fun: float
    grad: NDArray
    hess: Matrix | LinearOperator
    niter: int


class NTCGSolver(Solver):
    """Newton CG's solver.

    Parameters
    ----------
    fun
        Optimization objective function
    grad
        Optimization gradient function
    hess
        Optimization hessian function

    """

    def minimize(
        self,
        x0: NDArray,
        xtol: float = 1e-8,
        gtol: float = 1e-8,
        maxiter: int = 100,
        line_search: str | Callable[..., float] = "armijo",
        line_search_options: dict | None = None,
        precon_builder: str | Callable | None = None,
        precon_builder_options: dict | None = None,
        cg_maxiter_init: int | None = None,
        cg_maxiter_incr: int = 0,
        cg_maxiter: int | None = None,
        cg_options: dict | None = None,
        verbose: bool = False,
    ) -> NTCGResult:
        """Minimize optimization objective over constraints.

        Parameters
        ----------
        x0
            Initial guess for the solution.
        xtol
            Tolerance for the differences in `x`, by default 1e-8.
        gtol
            Tolerance for the gradient, by default 1e-8.
        maxiter
            Maximum number of iterations, by default 100.
        line_search
            Line search method, by default "armijo". Either a key of
            :py:data:`~msca.optim.line_search.line_search_map`, or a function
            called as ``line_search(grad, x, dx, **line_search_options)``
            that returns the step size.
        line_search_options
            Options for the line search method, by default None.
        precon_builder
            Preconditioner builder, by default None. Either a key of
            :py:data:`~msca.optim.precon.precon_builder_map`, or a builder
            called as ``precon_builder(x_pair, g_pair)`` that returns the
            preconditioner or None. A builder object keeps what it has
            learned, so pass a new one for each call unless the history
            should carry over.
        precon_builder_options
            Options to create the preconditioner builder when it is given by
            name, by default None.
        cg_maxiter_init
            Initial maximum number of CG iterations, by default None. If it is
            None, solver will try to use cg_maxiter as a constant cap of number
            of CG iterations. And if cg_maxiter is also None, there will be no
            cap.
        cg_maxiter_incr
            Increment of maximum number of CG iterations, by default 0. After
            the increment, the number of CG iterations will still be capped by
            cg_maxiter if cg_maxiter is not None.
        cg_maxiter
            Maximum number of CG iterations, by default None.
        cg_options
            Options for the CG function, by default None.
        verbose
            Indicator of if print out convergence history, by default False

        Returns
        -------
        NTCGResult
            Result of the solver.

        """

        # initialize the parameters
        x = x0.copy()
        line_search_fun = line_search
        if isinstance(line_search, str):
            line_search_fun = line_search_map[line_search]
        line_search_options = line_search_options or {}
        builder = precon_builder
        if isinstance(precon_builder, str):
            builder = precon_builder_map[precon_builder](
                **(precon_builder_options or {})
            )
        cg_options = dict(cg_options or {})

        def get_cg_maxiter(niter: int) -> int | None:
            if cg_maxiter_init is None and cg_maxiter is None:
                return None
            if cg_maxiter_init is None:
                return cg_maxiter
            result = cg_maxiter_init + cg_maxiter_incr * (niter - 1)
            if cg_maxiter is not None:
                result = min(result, cg_maxiter)
            return result

        g = self.grad(x)
        gnorm = np.max(np.abs(g))
        xdiff = 1.0
        step = 1.0
        niter = 0
        success = gnorm <= gtol
        failure = False

        x_pair = deque([x], maxlen=2)
        g_pair = deque([g], maxlen=2)

        if verbose:
            self._print_header()
            self._print_progress(niter, self.fun(x), gnorm, xdiff, step)

        while (not success) and (not failure) and (niter < maxiter):
            niter += 1

            # compute all directions
            cg_info = {"iter": 0}

            def cg_iter_counter(xk, cg_info):
                cg_info["iter"] += 1

            hess = self.hess(x)

            cg_options["callback"] = partial(cg_iter_counter, cg_info=cg_info)
            if builder is not None:
                cg_options["M"] = builder(x_pair, g_pair)
            cg_options["maxiter"] = get_cg_maxiter(niter)
            dx = cg(hess, -g, **cg_options)[0]

            # get step size
            step = line_search_fun(self.grad, x, dx, **line_search_options)
            x = x + step * dx

            # update f and gnorm
            g = self.grad(x)
            gnorm = np.max(np.abs(g))
            xdiff = step * np.max(np.abs(dx))

            x_pair.append(x)
            g_pair.append(g)

            fun = self.fun(x)
            if verbose:
                self._print_progress(
                    niter, fun, gnorm, xdiff, step, f"cg_iter={cg_info['iter']}"
                )
            success = gnorm <= gtol or xdiff <= xtol
            failure = not (
                np.isfinite(fun)
                and np.isfinite(gnorm)
                and np.isfinite(xdiff)
                and np.isfinite(step)
            )

        result = NTCGResult(
            x=x,
            success=success,
            fun=self.fun(x),
            grad=self.grad(x),
            hess=self.hess(x),
            niter=niter,
        )

        return result
