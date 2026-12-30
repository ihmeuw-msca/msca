from collections import deque

import numpy as np
import pytest

from msca.optim.precon import precon_builder_map
from msca.optim.precon.lbfgs import LBFGSPreconBuilder

rng = np.random.default_rng(123)
size = 6
hess = np.diag(np.arange(1.0, size + 1.0)) + 0.1 * np.ones((size, size))
vec = rng.standard_normal(size)
points = [rng.standard_normal(size) for _ in range(7)]


# gradient of the objective 0.5 * x' hess x - vec' x
def gradient(x):
    return hess.dot(x) - vec


def get_pairs(i: int) -> tuple[deque, deque]:
    x_pair = deque(points[i : i + 2], maxlen=2)
    g_pair = deque([gradient(x) for x in x_pair], maxlen=2)
    return x_pair, g_pair


def get_dense_inv_hess(num_pairs: int, rank: int) -> np.ndarray:
    """BFGS updates of the inverse Hessian with the last ``rank`` pairs,
    starting from a scaled identity matrix.

    """
    pairs = []
    for i in range(num_pairs):
        s = points[i + 1] - points[i]
        y = gradient(points[i + 1]) - gradient(points[i])
        pairs.append((s, y))
    pairs = pairs[-rank:]

    s, y = pairs[-1]
    inv_hess = s.dot(y) / y.dot(y) * np.identity(size)
    for s, y in pairs:
        r = 1 / y.dot(s)
        v = np.identity(size) - r * np.outer(y, s)
        inv_hess = v.T.dot(inv_hess).dot(v) + r * np.outer(s, s)
    return inv_hess


def to_dense(precon) -> np.ndarray:
    # apply the operator to one vector at a time, as the CG solver does
    return np.column_stack([precon.matvec(x) for x in np.identity(size)])


def test_precon_builder_map() -> None:
    assert precon_builder_map["lbfgs"] is LBFGSPreconBuilder


# With the information from only one iteration there is no preconditioner.
def test_single_iteration() -> None:
    builder = LBFGSPreconBuilder()
    x_pair = deque([points[0]], maxlen=2)
    g_pair = deque([gradient(points[0])], maxlen=2)
    assert builder(x_pair, g_pair) is None


@pytest.mark.parametrize("rank", [1, 3, 5])
@pytest.mark.parametrize("num_pairs", [1, 2, 4, 6])
def test_inv_hess(rank, num_pairs) -> None:
    builder = LBFGSPreconBuilder(rank=rank)
    for i in range(num_pairs):
        precon = builder(*get_pairs(i))

    assert precon.shape == (size, size)
    inv_hess = get_dense_inv_hess(num_pairs, rank)
    x = rng.standard_normal(size)
    assert np.allclose(precon.matvec(x), inv_hess.dot(x))
    assert np.allclose(to_dense(precon), inv_hess)


# The approximation satisfies the secant equation for the latest pair, and it
# is symmetric positive definite, which is required of a preconditioner.
def test_secant_equation_and_positive_definite() -> None:
    builder = LBFGSPreconBuilder(rank=3)
    for i in range(4):
        x_pair, g_pair = get_pairs(i)
        precon = builder(x_pair, g_pair)

    s, y = x_pair[1] - x_pair[0], g_pair[1] - g_pair[0]
    assert np.allclose(precon.matvec(y), s)

    inv_hess = to_dense(precon)
    assert np.allclose(inv_hess, inv_hess.T)
    assert np.all(np.linalg.eigvalsh(inv_hess) > 0)


def test_matvec_does_not_change_input() -> None:
    builder = LBFGSPreconBuilder()
    precon = builder(*get_pairs(0))
    x = rng.standard_normal(size)
    x_copy = x.copy()
    precon.matvec(x)
    assert np.array_equal(x, x_copy)


# The operator applies to a whole matrix as well as to a vector. Older scipy
# versions pass each column of the matrix with shape (n, 1).
def test_apply_to_matrix() -> None:
    builder = LBFGSPreconBuilder(rank=3)
    for i in range(3):
        precon = builder(*get_pairs(i))
    by_vector = np.column_stack([precon.matvec(x) for x in np.identity(size)])
    assert np.allclose(precon.dot(np.identity(size)), by_vector)
