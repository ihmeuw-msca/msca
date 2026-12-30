import numpy as np
import pytest

from msca.optim.prox import proj_capped_simplex

s = 2.0


def case0():
    x = np.array([1.0, 1.0, 1.0, 1.0])
    y = np.array([0.5, 0.5, 0.5, 0.5])
    return x, y


def case1():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    return x, y


def case2():
    x = np.array([2.0, 2.0, 3.0, 3.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    return x, y


@pytest.mark.parametrize(("x", "y"), [case0(), case1(), case2()])
def test_proj_capped_simplex(x, y):
    assert np.allclose(proj_capped_simplex(x, s), y)


# The sum has to be between the sum of the lower bounds and the sum of the
# upper bounds.
@pytest.mark.parametrize(
    ("s", "lb", "ub"),
    [
        (4.5, 0.0, 1.0),
        (-0.5, 0.0, 1.0),
        (1.0, np.array([0.5, 0.5, 0.5, 0.5]), 1.0),
        (3.0, 0.0, np.array([0.5, 0.5, 0.5, 0.5])),
    ],
)
def test_proj_capped_simplex_infeasible(s, lb, ub) -> None:
    with pytest.raises(ValueError, match="Cannot achieve the given sum"):
        proj_capped_simplex(np.ones(4), s, lb=lb, ub=ub)


@pytest.mark.parametrize(
    ("lb", "ub"),
    [(0.1, 0.8), (np.array([0.0, 0.1, 0.2, 0.3]), np.array([0.5, 1, 1, 2]))],
)
def test_proj_capped_simplex_bounds(lb, ub) -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = proj_capped_simplex(x, s, lb=lb, ub=ub)
    assert np.isclose(y.sum(), s)
    assert np.all(y >= lb - 1e-12)
    assert np.all(y <= ub + 1e-12)
    # the projection keeps the order of the free components
    free = (y > lb + 1e-8) & (y < ub - 1e-8)
    assert np.allclose(np.diff((x - y)[free]), 0.0)
