import numpy as np
import pytest

from msca.linalg.matrix import asmatrix
from msca.optim.solver import NTCGSolver

np.random.seed(123)
mat = asmatrix(np.diag(np.arange(1.0, 6.0)))
vec = np.random.randn(5)
sol = vec / np.arange(1.0, 6.0)


def objective(x):
    r = vec - mat.dot(x)
    return 0.5 * (r**2).sum()


def gradient(x):
    r = vec - mat.dot(x)
    return -mat.T.dot(r)


def hessian(x):
    return mat.T.dot(mat)


@pytest.mark.parametrize("precon_builder", [None, "lbfgs"])
def test_ntcgsolver(precon_builder):
    solver = NTCGSolver(objective, gradient, hessian)
    result = solver.minimize(
        x0=np.zeros(5),
        gtol=1e-10,
        xtol=0.0,
        precon_builder=precon_builder,
        cg_options={"rtol": 1e-12},
    )
    assert result.success
    assert np.allclose(result.x, sol)


def test_ntcgsolver_cg_options_not_modified():
    solver = NTCGSolver(objective, gradient, hessian)
    cg_options = {"rtol": 1e-12}
    solver.minimize(
        x0=np.zeros(5), precon_builder="lbfgs", cg_options=cg_options
    )
    assert cg_options == {"rtol": 1e-12}


def test_ntcgsolver_initial_point_is_solution():
    solver = NTCGSolver(objective, gradient, hessian)
    for maxiter in [0, 100]:
        result = solver.minimize(x0=sol.copy(), maxiter=maxiter)
        assert result.success
        assert result.niter == 0
        assert np.allclose(result.x, sol)


def test_ntcgsolver_maxiter_zero_not_converged():
    solver = NTCGSolver(objective, gradient, hessian)
    result = solver.minimize(x0=np.zeros(5), maxiter=0)
    assert not result.success
    assert result.niter == 0
    assert np.allclose(result.x, 0.0)


# The cap of the number of CG iterations starts from cg_maxiter_init, and
# increases by cg_maxiter_incr after each iteration until it reaches
# cg_maxiter. Without cg_maxiter_init the cap is cg_maxiter in all iterations.
@pytest.mark.parametrize(
    ("cg_maxiter_init", "cg_maxiter_incr", "cg_maxiter", "expected"),
    [
        (None, 0, None, [None, None, None, None]),
        (None, 3, 2, [2, 2, 2, 2]),
        (1, 0, None, [1, 1, 1, 1]),
        (2, 1, None, [2, 3, 4, 5]),
        (1, 2, 4, [1, 3, 4, 4]),
    ],
)
def test_ntcgsolver_cg_maxiter(
    monkeypatch, cg_maxiter_init, cg_maxiter_incr, cg_maxiter, expected
) -> None:
    from msca.optim.solver import ntcgsolver

    cg_maxiters = []

    def cg(hess, vec, **kwargs):
        cg_maxiters.append(kwargs["maxiter"])
        # not the solution, so that the solver keeps iterating
        return 1e-3 * vec, 0

    monkeypatch.setattr(ntcgsolver, "cg", cg)

    solver = NTCGSolver(objective, gradient, hessian)
    result = solver.minimize(
        x0=np.zeros(5),
        maxiter=4,
        cg_maxiter_init=cg_maxiter_init,
        cg_maxiter_incr=cg_maxiter_incr,
        cg_maxiter=cg_maxiter,
    )
    assert result.niter == 4
    assert cg_maxiters == expected


def test_ntcgsolver_line_search_options() -> None:
    solver = NTCGSolver(objective, gradient, hessian)
    result = solver.minimize(
        x0=np.zeros(5),
        maxiter=1,
        line_search_options={"step_init": 0.5},
        cg_options={"rtol": 1e-12},
    )
    assert np.allclose(result.x, 0.5 * sol)


# The solver stops when the objective is not finite.
def test_ntcgsolver_not_finite() -> None:
    solver = NTCGSolver(lambda x: np.nan, gradient, hessian)
    result = solver.minimize(x0=np.zeros(5), cg_maxiter=1)
    assert not result.success
    assert result.niter == 1


def test_ntcgsolver_verbose(capsys) -> None:
    solver = NTCGSolver(objective, gradient, hessian)
    result = solver.minimize(x0=np.zeros(5), verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "NTCGSolver:"
    assert len(lines) == result.niter + 2
    assert lines[1].startswith("niter=  0")
    assert all("cg_iter=" in line for line in lines[2:])

    solver.minimize(x0=np.zeros(5))
    assert capsys.readouterr().out == ""


# The line search and the preconditioner builder can be given as objects,
# with the same result as their names.
def test_ntcgsolver_line_search_function() -> None:
    from msca.optim.line_search import armijo_line_search

    solver = NTCGSolver(objective, gradient, hessian)
    options = {"gtol": 1e-10, "xtol": 0.0, "cg_options": {"rtol": 1e-12}}
    by_name = solver.minimize(np.zeros(5), line_search="armijo", **options)
    by_function = solver.minimize(
        np.zeros(5), line_search=armijo_line_search, **options
    )
    assert by_function.niter == by_name.niter
    assert np.array_equal(by_function.x, by_name.x)

    steps = []

    def half_step(grad, x, dx, scale=0.5):
        steps.append(scale)
        return scale

    result = solver.minimize(
        np.zeros(5),
        line_search=half_step,
        line_search_options={"scale": 0.25},
        maxiter=3,
    )
    assert steps == [0.25, 0.25, 0.25]
    assert result.niter == 3


def test_ntcgsolver_precon_builder_object() -> None:
    from msca.optim.precon import LBFGSPreconBuilder

    solver = NTCGSolver(objective, gradient, hessian)
    options = {"gtol": 1e-10, "xtol": 0.0, "cg_maxiter": 1}
    by_name = solver.minimize(
        np.zeros(5),
        precon_builder="lbfgs",
        precon_builder_options={"rank": 3},
        **options,
    )
    by_object = solver.minimize(
        np.zeros(5), precon_builder=LBFGSPreconBuilder(rank=3), **options
    )
    assert by_object.niter == by_name.niter
    assert np.array_equal(by_object.x, by_name.x)
