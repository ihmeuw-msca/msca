import numpy as np
import pytest

from msca.linalg.matrix import asmatrix
from msca.optim.solver import IPSolver, NTCGSolver, NTSolver, Solver


def test_solver_base() -> None:
    for solver_class in [NTSolver, NTCGSolver, IPSolver]:
        assert issubclass(solver_class, Solver)

    solver = Solver(fun=abs, grad=min, hess=max)
    assert (solver.fun, solver.grad, solver.hess) == (abs, min, max)


def test_print_progress(capsys) -> None:
    solver = Solver(None, None, None)
    solver._print_header()
    solver._print_progress(3, 1.5, 0.25, 0.125, 1.0)
    solver._print_progress(4, 1.5, 0.25, 0.125, 1.0, "m=1.00e-01")
    assert capsys.readouterr().out.splitlines() == [
        "Solver:",
        "niter=  3, fun=1.50e+00, gnorm=2.50e-01, xdiff=1.25e-01, step=1.00e+00",
        (
            "niter=  4, fun=1.50e+00, gnorm=2.50e-01, xdiff=1.25e-01, "
            "step=1.00e+00, m=1.00e-01"
        ),
    ]


# The three solvers share the names of their common options.
def _get_solvers() -> list[Solver]:
    mat = asmatrix(np.diag([1.0, 2.0, 3.0]))
    args = (
        lambda x: 0.5 * x.dot(mat.dot(x)) + 0.25 * np.sum(x**4),
        lambda x: mat.dot(x) + x**3,
        lambda x: asmatrix(mat + np.diag(3.0 * x**2)),
    )
    cmat, cvec = asmatrix(np.identity(3)), np.full(3, 10.0)
    return [NTSolver(*args), NTCGSolver(*args), IPSolver(*args, cmat, cvec)]


def test_common_options() -> None:
    x0 = np.array([1.0, -2.0, 3.0])
    for solver in _get_solvers():
        result = solver.minimize(x0, maxiter=2)
        assert result.niter == 2

        # a tiny initial step moves the solution less than a full step
        full = solver.minimize(x0, maxiter=1)
        tiny = solver.minimize(
            x0, maxiter=1, line_search_options={"step_init": 1e-3}
        )
        assert np.abs(tiny.x - x0).max() < np.abs(full.x - x0).max()


def test_removed_options() -> None:
    x0 = np.zeros(3)
    for solver in _get_solvers():
        for name in ["max_iter", "a_init", "a_const", "a_scale", "a_lb"]:
            with pytest.raises(TypeError, match=name):
                solver.minimize(x0, **{name: 1})
