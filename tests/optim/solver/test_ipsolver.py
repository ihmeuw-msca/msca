import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from msca.linalg.matrix import asmatrix
from msca.optim.solver import IPSolver

np.random.seed(123)
mat = asmatrix(np.eye(5))
vec = np.random.randn(5)
cmat = asmatrix(np.eye(5))
cvec = np.zeros(5)


def objective(x):
    r = vec - mat.dot(x)
    return 0.5 * (r**2).sum()


def gradient(x):
    r = vec - mat.dot(x)
    return -mat.T.dot(r)


def hessian(x):
    return mat.T.dot(mat)


def test_ipsolver():
    solver = IPSolver(objective, gradient, hessian, cmat, cvec)
    result = solver.minimize(
        x0=np.zeros(5), gtol=1e-10, xtol=0.0, mtol=1e-10, m_freq=1
    )
    assert result.success
    assert np.allclose(result.x, np.minimum(0, vec))


def test_ipsolver_initial_point_is_solution():
    # with slack and dual variables initialized at one and m_init = 1, the
    # KKT residual is zero at x0 = vec - 1 when cvec = vec
    solver = IPSolver(objective, gradient, hessian, cmat, vec)
    for max_iter in [0, 100]:
        result = solver.minimize(x0=vec - 1.0, mtol=1.0, max_iter=max_iter)
        assert result.success
        assert result.niter == 0
        assert np.allclose(result.x, vec - 1.0)


def test_ipsolver_max_iter_zero_not_converged():
    solver = IPSolver(objective, gradient, hessian, cmat, cvec)
    result = solver.minimize(x0=np.zeros(5), max_iter=0)
    assert not result.success
    assert result.niter == 0


# When the constraints are not active, the solution is the unconstrained one.
def test_ipsolver_inactive_constraints() -> None:
    solver = IPSolver(objective, gradient, hessian, cmat, np.full(5, 100.0))
    result = solver.minimize(
        x0=np.zeros(5), gtol=1e-10, xtol=0.0, mtol=1e-10, m_freq=1
    )
    assert result.success
    assert np.allclose(result.x, vec)
    assert result.maxcv == 0.0


# The solution satisfies the constraints, and it is the same for every
# combination of dense and sparse hessian and constraint matrices.
@pytest.mark.parametrize("hess_type", [np.asarray, csc_matrix, csr_matrix])
@pytest.mark.parametrize("cmat_type", [np.asarray, csc_matrix, csr_matrix])
def test_ipsolver_constraints(hess_type, cmat_type) -> None:
    hess_mat = asmatrix(hess_type(np.eye(5)))
    cons_mat = asmatrix(cmat_type(np.eye(5)))
    solver = IPSolver(objective, gradient, lambda x: hess_mat, cons_mat, cvec)
    result = solver.minimize(
        x0=np.zeros(5), gtol=1e-10, xtol=0.0, mtol=1e-10, m_freq=1
    )
    assert result.success
    assert np.allclose(result.x, np.minimum(0, vec))
    assert result.maxcv <= 1e-10
    assert np.all(cmat.dot(result.x) <= cvec + 1e-10)


# The barrier parameter is updated every m_freq iterations, and the solver
# does not succeed until it is below mtol.
def test_ipsolver_m_freq() -> None:
    solver = IPSolver(objective, gradient, hessian, cmat, cvec)
    kwargs = {"x0": np.zeros(5), "gtol": 1e-8, "xtol": 0.0, "mtol": 1e-6}
    result_freq1 = solver.minimize(m_freq=1, **kwargs)
    result_freq3 = solver.minimize(m_freq=3, **kwargs)
    assert result_freq1.success
    assert result_freq3.success
    assert result_freq1.niter < result_freq3.niter
    assert np.allclose(result_freq1.x, result_freq3.x, atol=1e-5)

    # the barrier parameter is never updated
    result = solver.minimize(m_freq=100, max_iter=20, **kwargs)
    assert not result.success
    assert result.niter == 20


def test_ipsolver_update_params() -> None:
    solver = IPSolver(objective, gradient, hessian, cmat, cvec)
    p = [np.zeros(5), np.ones(5), np.ones(5)]
    m = 1.0

    def get_gnorm(p):
        return np.max(np.abs(np.hstack(solver.get_kkt(p, m))))

    # The slack and the dual variables have to stay positive. With the
    # direction -4 for the slack variable the step is at most 0.99 / 4.
    dp = [np.zeros(5), np.full(5, -4.0), np.zeros(5)]
    step, p_next = solver._update_params(p, dp, m)
    assert step <= 0.99 / 4
    assert np.all(p_next[1] > 0)
    for i in range(3):
        assert np.allclose(p_next[i], p[i] + step * dp[i])
    dp = [np.zeros(5), np.zeros(5), np.full(5, -4.0)]
    step, p_next = solver._update_params(p, dp, m)
    assert step <= 0.99 / 4
    assert np.all(p_next[2] > 0)

    # a direction that reduces the KKT residual, the initial step is accepted
    dp = [-solver.get_kkt(p, m)[2], np.zeros(5), np.zeros(5)]
    step, p_next = solver._update_params(p, dp, m, a_init=0.1)
    assert step == 0.1
    assert get_gnorm(p_next) < get_gnorm(p)

    # a direction that increases the KKT residual, the step stops at the
    # lower bound
    dp = [solver.get_kkt(p, m)[2], np.zeros(5), np.zeros(5)]
    step, p_next = solver._update_params(p, dp, m, a_lb=0.5)
    assert step >= 0.5
    assert step * 0.9 < 0.5
    assert np.allclose(p_next[0], p[0] + step * dp[0])


def test_ipsolver_verbose(capsys) -> None:
    solver = IPSolver(objective, gradient, hessian, cmat, cvec)
    result = solver.minimize(x0=np.zeros(5), m_freq=1, verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "IPSolver:"
    assert len(lines) == result.niter + 2
    assert lines[1].startswith("niter=  0")
    assert all("m=" in line for line in lines[1:])

    solver.minimize(x0=np.zeros(5), m_freq=1)
    assert capsys.readouterr().out == ""
