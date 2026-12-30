import numpy as np
import pytest

from msca.optim.line_search import line_search_map
from msca.optim.line_search.armijo import armijo_line_search


# objective 0.5 * x'x, with minimum at zero
def gradient(x):
    return x


def test_line_search_map() -> None:
    assert line_search_map["armijo"] is armijo_line_search


# The Newton direction reaches the minimum, the initial step is accepted.
@pytest.mark.parametrize("step_init", [1.0, 0.5])
def test_initial_step_accepted(step_init) -> None:
    x = np.array([1.0, -2.0])
    step = armijo_line_search(gradient, x, -x, step_init=step_init)
    assert step == step_init


# With the direction -3x the gradient norm at x + step * dx is |1 - 3 step|
# times the current one. The condition |1 - 3 step| <= 1 - 0.01 step holds
# when step <= 2 / 3.01, the first step of the form 0.9**k below it is 0.9**4.
def test_step_shrinks() -> None:
    x = np.array([1.0, -2.0])
    dx = -3.0 * x
    step = armijo_line_search(gradient, x, dx)
    assert step == pytest.approx(0.9**4)

    gnorm_curr = np.max(np.abs(gradient(x)))
    gnorm_next = np.max(np.abs(gradient(x + step * dx)))
    assert gnorm_next <= (1 - 0.01 * step) * gnorm_curr


def test_step_scale_and_const() -> None:
    x = np.array([1.0, -2.0])
    dx = -3.0 * x
    # halving the step: 1 -> 0.5, and |1 - 1.5| = 0.5 <= 1 - 0.01 * 0.5
    assert armijo_line_search(gradient, x, dx, step_scale=0.5) == 0.5
    # a harder condition: |1 - 3 step| <= 1 - 0.9 step needs step <= 2 / 3.9
    step = armijo_line_search(gradient, x, dx, step_const=0.9)
    assert step == pytest.approx(0.9**7)


# In an ascent direction the condition never holds, the search stops at the
# last step that is not below the lower bound.
@pytest.mark.parametrize("step_lb", [0.5, 1e-3])
def test_step_lower_bound(step_lb) -> None:
    x = np.array([1.0, -2.0])
    step = armijo_line_search(gradient, x, x, step_lb=step_lb)
    assert step >= step_lb
    assert step * 0.9 < step_lb
