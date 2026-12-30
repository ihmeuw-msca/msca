from collections.abc import Callable

from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator

from msca.linalg.matrix import Matrix


class Solver:
    """Base class of the solvers.

    It holds the functions of the problem, and prints the convergence history
    when a solver runs with ``verbose=True``.

    Parameters
    ----------
    fun
        Optimization objective function
    grad
        Optimization gradient function
    hess
        Optimization hessian function

    """

    def __init__(
        self,
        fun: Callable[[NDArray], float],
        grad: Callable[[NDArray], NDArray],
        hess: Callable[[NDArray], Matrix | LinearOperator],
    ) -> None:
        self.fun = fun
        self.grad = grad
        self.hess = hess

    def _print_header(self) -> None:
        print(f"{type(self).__name__}:")

    def _print_progress(
        self,
        niter: int,
        fun: float,
        gnorm: float,
        xdiff: float,
        step: float,
        extra: str = "",
    ) -> None:
        line = (
            f"{niter=:3d}, {fun=:.2e}, {gnorm=:.2e}, {xdiff=:.2e}, {step=:.2e}"
        )
        print(line + (f", {extra}" if extra else ""))
