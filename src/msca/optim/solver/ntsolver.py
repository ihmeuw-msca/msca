from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from msca.linalg.matrix import Matrix
from msca.optim.line_search import armijo_line_search
from msca.optim.solver.base import Solver


@dataclass
class NTResult:
    """Newton's solver result.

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
    hess: Matrix
    niter: int


class NTSolver(Solver):
    """Newton's solver.

    Parameters
    ----------
    fun
        Optimization objective function
    grad
        Optimization gradient function
    hess
        Optimization hessian function

    """

    def _update_params(
        self,
        x: NDArray,
        dx: NDArray,
        a_init: float = 1.0,
        a_const: float = 0.01,
        a_scale: float = 0.9,
        a_lb: float = 1e-3,
    ) -> tuple[float, NDArray]:
        """Update parameters with line search.

        Parameters
        ----------
        x
            Current parameters.
        dx
            Search direction for the parameters.
        a_init
            Initial step size, by default 1.0.
        a_const
            Constant for the line search condition, the larger the harder, by
            default 0.01.
        a_scale
            Shrinkage factor for step size, by default 0.9.
        a_lb
            Lower bound of the step size when the step size is below this bound
            the line search will be terminated.

        Returns
        -------
        tuple[float, NDArray]
            The step size in the given direction and the updated parameters.

        """
        a = armijo_line_search(self.grad, x, dx, a_init, a_const, a_scale, a_lb)
        return a, x + a * dx

    def minimize(
        self,
        x0: NDArray,
        xtol: float = 1e-8,
        gtol: float = 1e-8,
        max_iter: int = 100,
        a_init: float = 1.0,
        a_const: float = 0.01,
        a_scale: float = 0.9,
        a_lb: float = 1e-3,
        verbose: bool = False,
        mat_solve_method: str = "",
        mat_solve_options: dict | None = None,
    ) -> NTResult:
        """Minimize optimization objective over constraints.

        Parameters
        ----------
        x0
            Initial guess for the solution.
        xtol
            Tolerance for the differences in `x`, by default 1e-8.
        gtol
            Tolerance for the gradient, by default 1e-8.
        max_iter
            Maximum number of iterations, by default 100.
        a_init
            Initial step size, by default 1.0.
        a_const
            Constant for the line search condition, the larger the harder, by
            default 0.01.
        a_scale
            Shrinkage factor for step size, by default 0.9.
        a_lb
            Lower bound of the step size when the step size is below this bound
            the line search will be terminated.
        verbose
            Indicator of if print out convergence history, by default False
        mat_solve_method
            Method to solve the linear system, by default "".
        mat_solve_options
            Options for the linear system solver, by default None.

        Returns
        -------
        NTResult
            Result of the solver.

        """

        # initialize the parameters
        x = x0.copy()
        mat_solve_options = mat_solve_options or {}

        g = self.grad(x)
        gnorm = np.max(np.abs(g))
        xdiff = 1.0
        step = 1.0
        niter = 0
        success = gnorm <= gtol

        if verbose:
            self._print_header()
            self._print_progress(niter, self.fun(x), gnorm, xdiff, step)

        while (not success) and (niter < max_iter):
            niter += 1

            # compute all directions
            dx = -self.hess(x).solve(
                g, method=mat_solve_method, **mat_solve_options
            )

            # get step size
            step, x = self._update_params(x, dx, a_init, a_const, a_scale, a_lb)

            # update f and gnorm
            g = self.grad(x)
            gnorm = np.max(np.abs(g))
            xdiff = step * np.max(np.abs(dx))

            if verbose:
                self._print_progress(niter, self.fun(x), gnorm, xdiff, step)
            success = gnorm <= gtol or xdiff <= xtol

        result = NTResult(
            x=x,
            success=success,
            fun=self.fun(x),
            grad=self.grad(x),
            hess=self.hess(x),
            niter=niter,
        )

        return result
