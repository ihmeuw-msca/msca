"""Backtracking, the loop under the line search methods and the solvers."""

from collections.abc import Callable


def backtrack(
    norm_next: Callable[[float], float],
    norm_curr: Callable[[], float],
    step_init: float = 1.0,
    step_const: float = 0.01,
    step_scale: float = 0.9,
    step_lb: float = 1e-3,
) -> float:
    """Shrink the step until the residual norm decreases enough.

    The step is accepted when
    ``norm_next(step) <= (1 - step_const * step) * norm_curr()``. This is the
    loop shared by
    :py:func:`~msca.optim.line_search.armijo.armijo_line_search`, which
    applies it to the gradient, and :py:class:`~msca.optim.solver.IPSolver`,
    which applies it to the KKT system.

    Parameters
    ----------
    norm_next
        Norm of the residual after a step of the given size.
    norm_curr
        Norm of the residual at the current point.
    step_init
        Initial step size, by default 1.0.
    step_const
        Constant for the line search condition, the larger the harder, by
        default 0.01.
    step_scale
        Shrinkage factor for step size, by default 0.9.
    step_lb
        Lower bound of the step size when the step size is below this bound
        the line search will be terminated.

    Returns
    -------
    float
        The step size.

    """
    step = step_init
    next_norm = norm_next(step)
    curr_norm = norm_curr()

    while next_norm > (1 - step_const * step) * curr_norm:
        if step * step_scale < step_lb:
            break
        step *= step_scale
        next_norm = norm_next(step)

    return step
