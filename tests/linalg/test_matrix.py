import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from msca.linalg.matrix import (
    Matrix,
    NumpyMatrix,
    asmatrix,
    matrix_classes,
)


@pytest.fixture
def mat():
    return np.array([[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize("x", [np.ones(2), np.ones((2, 2))])
@pytest.mark.parametrize("matrix_class", matrix_classes)
def test_dot(mat, x, matrix_class):
    mat = matrix_class(mat)
    result = mat.dot(x)
    assert np.allclose(result, mat.to_numpy().dot(x))
    if x.ndim == 2:
        assert isinstance(result, Matrix)


@pytest.mark.parametrize("x", [np.array([1.0, 2.0])])
@pytest.mark.parametrize("matrix_class", matrix_classes)
def test_scale_rows(mat, x, matrix_class):
    mat = matrix_class(mat)
    result = mat.scale_rows(x)
    assert isinstance(result, Matrix)
    assert np.allclose(result.to_numpy(), mat.to_numpy() * x[:, np.newaxis])


@pytest.mark.parametrize("x", [np.array([1.0, 2.0])])
@pytest.mark.parametrize("matrix_class", matrix_classes)
def test_scale_cols(mat, x, matrix_class):
    mat = matrix_class(mat)
    result = mat.scale_cols(x)
    assert isinstance(result, Matrix)
    assert np.allclose(result.to_numpy(), mat.to_numpy() * x)


@pytest.mark.parametrize("x", [np.array([1.0, 2.0])])
@pytest.mark.parametrize("matrix_class", matrix_classes)
def test_solve(mat, x, matrix_class):
    mat = matrix_class(mat)
    result = mat.solve(x)
    assert np.allclose(x, mat.dot(result))


@pytest.mark.parametrize("x", [np.array([1.0, 2.0])])
@pytest.mark.parametrize("matrix_class", matrix_classes)
def test_solve_cg(x, matrix_class):
    # cg requires a symmetric positive definite matrix
    mat = matrix_class(np.array([[2.0, 1.0], [1.0, 3.0]]))
    result = mat.solve(x, method="cg")
    assert isinstance(result, np.ndarray)
    assert np.allclose(x, mat.dot(result))


@pytest.mark.parametrize("matrix_class", matrix_classes)
def test_solve_cg_not_converged(matrix_class):
    mat = matrix_class(np.diag(np.arange(1.0, 11.0)))
    with pytest.raises(RuntimeError, match="CG convergence not achieved"):
        mat.solve(np.ones(10), method="cg", maxiter=1)


@pytest.mark.parametrize("matrix_class", matrix_classes)
def test_solve_unsupported_method(mat, matrix_class):
    mat = matrix_class(mat)
    with pytest.raises(ValueError, match="is not supported"):
        mat.solve(np.ones(2), method="bogus")


@pytest.mark.parametrize("matrix_class", matrix_classes)
def test_to_numpy(mat, matrix_class):
    mat = matrix_class(mat)
    assert isinstance(mat.to_numpy(), np.ndarray)


@pytest.mark.parametrize(
    "mat", [np.eye(2), csc_matrix(np.eye(2)), csr_matrix(np.eye(2))]
)
def test_asmatrix(mat):
    mat = asmatrix(mat)
    assert isinstance(mat, Matrix)


@pytest.mark.parametrize("data", [np.ones(2), np.ones((2, 2, 2)), 1.0])
def test_numpy_matrix_not_two_dimensional(data):
    with pytest.raises(ValueError, match="two dimensional"):
        NumpyMatrix(data)


@pytest.mark.parametrize(
    "operation",
    [
        lambda mat: mat @ np.ones(2),
        lambda mat: np.ones(2) @ mat,
        lambda mat: mat.T @ np.ones(2),
        lambda mat: mat.sum(axis=0),
        lambda mat: mat.mean(axis=1),
        lambda mat: mat[0],
        lambda mat: mat[:, 0],
        lambda mat: mat[None],
    ],
)
def test_numpy_matrix_non_matrix_result(mat, operation):
    """Results that are not two dimensional are plain numpy arrays."""
    result = operation(NumpyMatrix(mat))
    assert type(result) is np.ndarray
    assert result.ndim != 2
    assert np.allclose(result, operation(mat))


@pytest.mark.parametrize(
    "operation",
    [lambda mat: mat.sum(), lambda mat: mat[0, 0]],
)
def test_numpy_matrix_scalar_result(mat, operation):
    result = operation(NumpyMatrix(mat))
    assert isinstance(result, np.floating)
    assert result == operation(mat)


@pytest.mark.parametrize(
    "operation",
    [
        lambda mat: mat @ np.ones((2, 2)),
        lambda mat: mat * 2.0,
        lambda mat: mat + mat,
        lambda mat: mat.T,
        lambda mat: mat[:1],
        lambda mat: mat.sum(axis=0, keepdims=True),
    ],
)
def test_numpy_matrix_matrix_result(mat, operation):
    """Results that are two dimensional stay as matrices."""
    result = operation(NumpyMatrix(mat))
    assert isinstance(result, NumpyMatrix)
    assert np.allclose(result.to_numpy(), operation(mat))
