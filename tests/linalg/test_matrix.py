import numpy as np
import pytest
from scipy.sparse import (
    coo_array,
    csc_array,
    csc_matrix,
    csr_array,
    csr_matrix,
)

from msca.linalg.matrix import (
    CSCMatrix,
    CSRMatrix,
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
    ("matrix_class", "transpose_class"),
    [
        (NumpyMatrix, NumpyMatrix),
        (CSCMatrix, CSRMatrix),
        (CSRMatrix, CSCMatrix),
    ],
)
def test_transpose(mat, matrix_class, transpose_class):
    result = matrix_class(mat).T
    assert type(result) is transpose_class
    assert np.allclose(result.to_numpy(), mat.T)
    assert type(result.T) is matrix_class
    assert np.allclose(result.T.to_numpy(), mat)


@pytest.mark.parametrize("matrix_class", matrix_classes)
def test_repr(mat, matrix_class):
    assert repr(matrix_class(mat)) == f"{matrix_class.__name__}(shape=(2, 2))"


@pytest.mark.parametrize(
    ("mat", "matrix_class"),
    [
        (np.eye(2), NumpyMatrix),
        (csc_matrix(np.eye(2)), CSCMatrix),
        (csr_matrix(np.eye(2)), CSRMatrix),
        (csc_array(np.eye(2)), CSCMatrix),
        (csr_array(np.eye(2)), CSRMatrix),
    ],
)
def test_asmatrix(mat, matrix_class):
    result = asmatrix(mat)
    assert type(result) is matrix_class
    assert np.allclose(result.to_numpy(), np.eye(2))


@pytest.mark.parametrize("sparse_array", [csc_array, csr_array])
def test_asmatrix_sparse_array(mat, sparse_array):
    """A matrix from a sparse array works the same as the one from a sparse
    matrix, including the matrix product with ``*``."""
    result = asmatrix(sparse_array(mat))
    x = np.array([1.0, 2.0])
    assert np.allclose(result.dot(x), mat.dot(x))
    assert np.allclose(result.dot(mat).to_numpy(), mat.dot(mat))
    assert np.allclose((result * result).toarray(), mat.dot(mat))
    assert np.allclose(result.T.to_numpy(), mat.T)
    assert np.allclose(result.scale_rows(x).to_numpy(), x[:, None] * mat)
    assert np.allclose(result.scale_cols(x).to_numpy(), mat * x)
    assert np.allclose(result.solve(x), np.linalg.solve(mat, x))


@pytest.mark.parametrize("matrix_class", matrix_classes)
def test_asmatrix_matrix(mat, matrix_class):
    """A matrix is returned as it is."""
    mat = matrix_class(mat)
    assert asmatrix(mat) is mat


@pytest.mark.parametrize(
    "data",
    [[[1.0, 0.0], [0.0, 1.0]], 1.0, "matrix", coo_array(np.eye(2))],
)
def test_asmatrix_unsupported_type(data):
    with pytest.raises(TypeError, match="Cannot convert"):
        asmatrix(data)


@pytest.mark.parametrize("convert", [asmatrix, CSRMatrix, CSCMatrix])
def test_sparse_matrix_not_two_dimensional(convert):
    with pytest.raises(ValueError, match="two dimensional"):
        convert(csr_array(np.ones(3)))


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
        lambda mat: mat.ravel(),
        lambda mat: mat.flatten(),
        lambda mat: mat.reshape(4),
        lambda mat: mat.reshape(1, 2, 2),
        lambda mat: mat.diagonal(),
        lambda mat: mat.take([0, 1]),
        lambda mat: mat.compress([True, False, True]),
        lambda mat: mat.repeat(2),
        lambda mat: np.dot(mat, np.ones(2)),
        lambda mat: np.inner(mat, np.ones(2)),
        lambda mat: np.ravel(mat),
        lambda mat: np.diag(mat),
        lambda mat: np.reshape(mat, 4),
        lambda mat: np.expand_dims(mat, 0),
        lambda mat: np.sort(mat, axis=None),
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
        lambda mat: mat.reshape(1, 4),
        lambda mat: mat.take([0, 1], axis=1),
        lambda mat: mat.repeat(2, axis=0),
        lambda mat: np.dot(mat, mat),
    ],
)
def test_numpy_matrix_matrix_result(mat, operation):
    """Results that are two dimensional stay as matrices."""
    result = operation(NumpyMatrix(mat))
    assert isinstance(result, NumpyMatrix)
    assert np.allclose(result.to_numpy(), operation(mat))


def test_numpy_matrix_function_with_many_results(mat):
    """Each result of a numpy function is a matrix only when it is two
    dimensional."""
    sym = NumpyMatrix(mat + mat.T)
    result = np.linalg.eigh(sym)
    expected = np.linalg.eigh(mat + mat.T)
    assert type(result) is type(expected)
    assert type(result.eigenvalues) is np.ndarray
    assert isinstance(result.eigenvectors, NumpyMatrix)
    assert np.allclose(result.eigenvalues, expected.eigenvalues)

    parts = np.split(NumpyMatrix(mat), 2, axis=1)
    assert isinstance(parts, list)
    assert all(isinstance(part, NumpyMatrix) for part in parts)
