import numpy as np
import pytest

from msca.linalg.matrix import asmatrix
from msca.optim.solver import NTSolver

np.random.seed(123)
mat = asmatrix(np.eye(5))
vec = np.random.randn(5)


def objective(x):
    r = vec - mat.dot(x)
    return 0.5 * (r**2).sum()


def gradient(x):
    r = vec - mat.dot(x)
    return -mat.T.dot(r)


def hessian(x):
    return mat.T.dot(mat)


def test_ntsolver():
    solver = NTSolver(
        objective,
        gradient,
        hessian,
    )
    result = solver.minimize(
        x0=np.zeros(5),
        gtol=1e-10,
        xtol=0.0,
    )
    assert result.success
    assert np.allclose(result.x, vec)


def test_ntsolver_initial_point_is_solution():
    solver = NTSolver(objective, gradient, hessian)
    for max_iter in [0, 100]:
        result = solver.minimize(x0=vec.copy(), max_iter=max_iter)
        assert result.success
        assert result.niter == 0
        assert np.allclose(result.x, vec)


def test_ntsolver_max_iter_zero_not_converged():
    solver = NTSolver(objective, gradient, hessian)
    result = solver.minimize(x0=np.zeros(5), max_iter=0)
    assert not result.success
    assert result.niter == 0
    assert np.allclose(result.x, 0.0)


# objective sqrt(1 + x'x), the Newton step from x is -|x|^2 x, it overshoots
# and the gradient norm increases when |x| > 1
def other_objective(x):
    return np.sqrt(1 + x.dot(x))


def other_gradient(x):
    return x / np.sqrt(1 + x.dot(x))


def other_hessian(x):
    s = 1 + x.dot(x)
    return asmatrix((np.identity(x.size) - np.outer(x, x) / s) / np.sqrt(s))


def test_ntsolver_line_search() -> None:
    solver = NTSolver(other_objective, other_gradient, other_hessian)
    x0 = np.array([1.5])

    # without the line search, the iterations diverge
    x = x0 - other_hessian(x0).solve(other_gradient(x0))
    assert np.abs(x[0]) > np.abs(x0[0])

    result = solver.minimize(x0=x0, gtol=1e-10, xtol=0.0)
    assert result.success
    assert np.allclose(result.x, 0.0)


def test_ntsolver_update_params() -> None:
    solver = NTSolver(objective, gradient, hessian)
    x = np.zeros(5)
    dx = vec - x

    # the Newton direction, the initial step is accepted
    step, x_next = solver._update_params(x, dx)
    assert step == 1.0
    assert np.allclose(x_next, vec)

    # three times the Newton direction, the gradient norm at x + step * dx is
    # |1 - 3 step| times the current one, see the test of armijo_line_search
    step, x_next = solver._update_params(x, 3.0 * dx)
    assert step == pytest.approx(0.9**4)
    assert np.allclose(x_next, x + step * 3.0 * dx)

    # an ascent direction, the step stops at the lower bound
    step, x_next = solver._update_params(x, -dx, a_lb=0.5)
    assert step >= 0.5
    assert step * 0.9 < 0.5
    assert np.allclose(x_next, x - step * dx)


def test_ntsolver_verbose(capsys) -> None:
    solver = NTSolver(objective, gradient, hessian)
    result = solver.minimize(x0=np.zeros(5), verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "NTSolver:"
    assert len(lines) == result.niter + 2
    assert lines[1].startswith("niter=  0")

    solver.minimize(x0=np.zeros(5))
    assert capsys.readouterr().out == ""
