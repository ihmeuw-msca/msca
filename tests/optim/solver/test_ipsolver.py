import numpy as np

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
