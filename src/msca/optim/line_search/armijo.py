from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from msca.optim.line_search.base import backtrack


def armijo_line_search(
    gradient: Callable[[NDArray], NDArray],
    x: NDArray,
    dx: NDArray,
    step_init: float = 1.0,
    step_const: float = 0.01,
    step_scale: float = 0.9,
    step_lb: float = 1e-3,
) -> float:
    """Armijo line search.

    Parameters
    ----------
    gradient
        Gradient function of the objective.
    x
        Current parameters.
    dx
        Search direction for the parameters.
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
        The step size in the given direction.

    """
    return backtrack(
        lambda step: np.max(np.abs(gradient(x + step * dx))),
        lambda: np.max(np.abs(gradient(x))),
        step_init,
        step_const,
        step_scale,
        step_lb,
    )
