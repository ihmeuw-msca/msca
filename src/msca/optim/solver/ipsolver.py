from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from msca.linalg.matrix import Matrix, asmatrix
from msca.optim.line_search import backtrack
from msca.optim.solver.base import Solver


@dataclass
class IPResult:
    """Interior point solver result.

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
    maxcv
        The maximum constraint violation.

    """

    x: NDArray
    success: bool
    fun: float
    grad: NDArray
    hess: Matrix
    niter: int
    maxcv: float


class IPSolver(Solver):
    """Interior point solver.

    Parameters
    ----------
    fun
        The optimization objective function.
    grad
        The optimization gradient function.
    hess
        The optimization hessian function.
    cmat
        The constraint linear mapping.
    cvec
        The constraint bounds.

    Notes
    -----
    The hessian and the constraint matrix can be dense or sparse
    independently. When one is dense and the other is sparse, the linear
    system of each iteration is dense, and it is solved with the dense solver.

    """

    def __init__(
        self,
        fun: Callable[[NDArray], float],
        grad: Callable[[NDArray], NDArray],
        hess: Callable[[NDArray], Matrix],
        cmat: Matrix,
        cvec: NDArray,
    ) -> None:
        super().__init__(fun, grad, hess)
        self.cmat = cmat
        self.cvec = cvec

    def get_kkt(self, p: list[NDArray], m: float) -> list[NDArray]:
        """Get the KKT system.

        Parameters
        ----------
        p : list[NDArray]
            A list a parameters, including x, s, and v, where s is the slackness
            variable and v is the dual variable for the constraints.
        m
            Interior point method barrier variable.

        Returns
        -------
        list[NDArray]
            The KKT system with three components.

        """
        return [
            self.cmat.dot(p[0]) + p[1] - self.cvec,
            p[1] * p[2] - m,
            self.grad(p[0]) + self.cmat.T.dot(p[2]),
        ]

    def _update_params(
        self,
        p: list[NDArray],
        dp: list[NDArray],
        m: float,
        a_init: float = 1.0,
        a_const: float = 0.01,
        a_scale: float = 0.9,
        a_lb: float = 1e-3,
    ) -> tuple[float, list[NDArray]]:
        """Update parameters with line search.

        Parameters
        ----------
        p : list[NDArray]
            A list a parameters, including x, s, and v, where s is the slackness
            variable and v is the dual variable for the constraints.
        dp : list[NDArray]
            A list of direction for the parameters.
        m
            Interior point method barrier variable.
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
        tuple[float, list[NDArray]]
            The step size in the given direction and the updated parameters.

        """
        a = a_init
        for i in [1, 2]:
            indices = dp[i] < 0.0
            if not any(indices):
                continue
            a = 0.99 * np.minimum(a, np.min(-p[i][indices] / dp[i][indices]))

        def step_to(a: float) -> list[NDArray]:
            return [v + a * dv for v, dv in zip(p, dp)]

        def kkt_norm(q: list[NDArray]) -> float:
            return np.max(np.abs(np.hstack(self.get_kkt(q, m))))

        gnorm_curr = kkt_norm(p)
        a = backtrack(
            lambda a: kkt_norm(step_to(a)),
            lambda: gnorm_curr,
            a,
            a_const,
            a_scale,
            a_lb,
        )
        return a, step_to(a)

    def minimize(
        self,
        x0: NDArray,
        xtol: float = 1e-8,
        gtol: float = 1e-8,
        mtol: float = 1e-6,
        max_iter: int = 100,
        m_init: float = 1.0,
        m_freq: int = 5,
        m_scale: float = 0.5,
        a_init: float = 1.0,
        a_const: float = 0.01,
        a_scale: float = 0.9,
        a_lb: float = 1e-3,
        verbose: bool = False,
        mat_solve_method: str = "",
        mat_solve_options: dict | None = None,
    ) -> IPResult:
        """Minimize optimization objective over constraints.

        Parameters
        ----------
        x0
            Initial guess for the solution.
        xtol
            Tolerance for the differences in `x`, by default 1e-8.
        gtol
            Tolerance for the KKT system, by default 1e-8.
        mtol
            Tolerance for the log barrier parameter m, by default 1e-6.
        max_iter
            Maximm number of iterations, by default 100.
        m_init
            Initial interior point bairrier parameter, by default 1.0.
        m_freq
            Parameter m updating frequency, by default 5.
        m_scale
            Shrinkage factor for m updates, by default 0.5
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
        IPResult
            The result of the solver.

        """

        # initialize the parameters
        p = [
            x0,
            np.ones(self.cvec.size),
            np.ones(self.cvec.size),
        ]
        mat_solve_options = mat_solve_options or {}

        m = m_init
        f = self.get_kkt(p, m)
        gnorm = np.max(np.abs(np.hstack(f)))
        xdiff = 1.0
        step = 1.0
        niter = 0
        success = gnorm <= gtol and m <= mtol

        if verbose:
            self._print_header()
            self._print_progress(
                niter, self.fun(p[0]), gnorm, xdiff, step, f"{m=:.2e}"
            )

        while (not success) and (niter < max_iter):
            niter += 1

            # cache convenient variables
            sv_vec = p[2] / p[1]
            sf2_vec = f[1] / p[1]
            csv_mat = self.cmat.scale_rows(sv_vec)

            # compute all directions
            mat = self.hess(p[0]) + csv_mat.T.dot(self.cmat)
            if not isinstance(mat, Matrix):
                # sum of a dense and a sparse matrix is dense
                mat = asmatrix(np.asarray(mat))
            vec = -f[2] + self.cmat.T.dot(sf2_vec - sv_vec * f[0])
            dx = mat.solve(vec, method=mat_solve_method, **mat_solve_options)
            ds = -f[0] - self.cmat.dot(dx)
            dv = -sf2_vec - sv_vec * ds
            dp = [dx, ds, dv]

            # get step size
            step, p = self._update_params(
                p, dp, m, a_init, a_const, a_scale, a_lb
            )

            # update m
            if niter % m_freq == 0:
                m = max(m_scale * m, 0.1 * p[1].dot(p[2]) / len(p[1]))

            # update f and gnorm
            f = self.get_kkt(p, m)
            gnorm = np.max(np.abs(np.hstack(f)))
            xdiff = step * np.max(np.abs(dp[0]))

            if verbose:
                self._print_progress(
                    niter, self.fun(p[0]), gnorm, xdiff, step, f"{m=:.2e}"
                )
            success = (gnorm <= gtol or xdiff <= xtol) and (m <= mtol)

        result = IPResult(
            x=p[0],
            success=success,
            fun=self.fun(p[0]),
            grad=self.grad(p[0]),
            hess=self.hess(p[0]),
            niter=niter,
            maxcv=float(np.maximum(0.0, self.cmat.dot(p[0]) - self.cvec).max()),
        )

        return result
