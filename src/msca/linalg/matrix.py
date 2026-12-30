from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import scipy as sp
from numpy.typing import ArrayLike, NDArray


class Matrix(ABC):
    """A matrix wrapper class that unifies the interfaces for different types
    of array.

    Implemented by :py:class:`NumpyMatrix` (dense), :py:class:`CSRMatrix` and
    :py:class:`CSCMatrix` (sparse); use :py:func:`asmatrix` to convert. All
    provide ``dot``, ``scale_rows``, ``scale_cols``, ``solve``, ``T`` and
    ``to_numpy``.

    Raises
    ------
    ValueError
        Raised when the number of dimension is not two.

    Examples
    --------
    >>> import numpy as np
    >>> from msca.linalg import asmatrix
    >>> mat = asmatrix(np.diag([1.0, 2.0]))
    >>> mat.dot(np.ones(2))
    array([1., 2.])
    >>> mat.solve(np.ones(2))
    array([1. , 0.5])

    """

    @property
    @abstractmethod
    def T(self) -> Matrix:
        """Transpose of the matrix."""

    @abstractmethod
    def dot(self, x: ArrayLike) -> NDArray | Matrix:
        """Dot product operator for the matrix.

        Parameters
        ----------
        x
            Give vector or matrix.

        Returns
        -------
        NDArray | Matrix
            Results of the dot product. If the result is two dimensional it will
            be an instance of the :py:class:`Matrix` class.

        """

    @abstractmethod
    def scale_rows(self, x: ArrayLike) -> Matrix:
        """Scale rows of the matrix.

        Parameters
        ----------
        x
            A vector that contains scalings for rows of the matrix. The size of
            the vector should align with the number of rows of the matrix.

        Returns
        -------
        Matrix
            The scaled matrix.

        """

    @abstractmethod
    def scale_cols(self, x: ArrayLike) -> Matrix:
        """Scale columns of the matrix.

        Parameters
        ----------
        x
            A vector that contains scalings for columns of the matrix. The size
            of the vector should align with the number of columns of the matrix.

        Returns
        -------
        Matrix
            The scaled matrix.

        """

    @abstractmethod
    def solve(self, x: ArrayLike, method: str = "", **kwargs) -> NDArray:
        """Solve the linear system.

        Parameters
        ----------
        x
            A vector that represent the right hand side of the linear equation.
            The size of the vector should align with the number of rows of the
            matrix.
        method
            Solver to use, by default "", the direct solver. The other option
            is "cg", the conjugate gradient method.
        **kwargs
            Passed to the solver.

        Returns
        -------
        NDArray
            The solution of the linear system.

        """

    @abstractmethod
    def to_numpy(self) -> NDArray:
        """Convert to a numpy array.

        Returns
        -------
        NDArray
            A numpy representation of the matrix.

        """


def _plain_if_not_2d(result: Any) -> Any:
    """Turn :py:class:`NumpyMatrix` results that are not two dimensional into
    plain numpy arrays, including the ones inside of a tuple or a list.

    """
    if isinstance(result, NumpyMatrix) and result.ndim != 2:
        return np.asarray(result)
    if isinstance(result, tuple | list):
        items = map(_plain_if_not_2d, result)
        if hasattr(result, "_make"):  # named tuple, e.g. from np.linalg.eigh
            return result._make(items)
        return type(result)(items)
    return result


def _plain_if_not_2d_method(name: str) -> Any:
    method = getattr(np.ndarray, name)

    def wrapper(self, *args, **kwargs):
        return _plain_if_not_2d(method(self, *args, **kwargs))

    wrapper.__name__ = name
    wrapper.__doc__ = method.__doc__
    return wrapper


def _check_sparse_ndim(args: tuple) -> None:
    if args and sp.sparse.issparse(args[0]) and args[0].ndim != 2:
        raise ValueError("Matrix must be two dimensional.")


class NumpyMatrix(np.ndarray, Matrix):
    """Dense matrix. Works like a numpy array, except that results that are
    not two dimensional are plain numpy arrays."""

    def __new__(cls, *args, **kwargs):
        data = np.asarray(*args, **kwargs)
        if data.ndim != 2:
            raise ValueError("Matrix must be two dimensional.")
        return data.view(cls)

    def __array_wrap__(self, array, context=None, return_scalar=False):
        # non-2D results are plain arrays, not matrices
        if array.ndim != 2:
            array = np.asarray(array)
            return array[()] if return_scalar else array
        return np.asarray(array).view(type(self))

    def __array_function__(self, func, types, args, kwargs):
        # same as above, for numpy functions like np.dot and np.ravel
        result = super().__array_function__(func, types, args, kwargs)
        return _plain_if_not_2d(result)

    def __getitem__(self, key):
        return _plain_if_not_2d(super().__getitem__(key))

    compress = _plain_if_not_2d_method("compress")
    diagonal = _plain_if_not_2d_method("diagonal")
    flatten = _plain_if_not_2d_method("flatten")
    ravel = _plain_if_not_2d_method("ravel")
    repeat = _plain_if_not_2d_method("repeat")
    reshape = _plain_if_not_2d_method("reshape")
    take = _plain_if_not_2d_method("take")

    def dot(self, x: ArrayLike) -> NDArray | Matrix:
        """Dot product operator for the matrix.

        Parameters
        ----------
        x
            Give vector or matrix.

        Returns
        -------
        NDArray | Matrix
            Results of the dot product. If the result is two dimensional it will
            be an instance of the :py:class:`Matrix` class.

        """
        return np.dot(self, x)

    def scale_rows(self, x: ArrayLike) -> NumpyMatrix:
        return np.asarray(x)[:, np.newaxis] * self

    def scale_cols(self, x: ArrayLike) -> NumpyMatrix:
        return self * np.asarray(x)

    def solve(self, x: ArrayLike, method: str = "", **kwargs) -> NDArray:
        x = np.asarray(x)
        if method == "":
            result = np.linalg.solve(self, x, **kwargs)
        elif method == "cg":
            result, info = sp.sparse.linalg.cg(self, x, **kwargs)
            if info != 0:
                raise RuntimeError(
                    f"CG convergence not achieved. with {info=:}"
                )
        else:
            raise ValueError(f"{method=:} is not supported.")
        return result

    def to_numpy(self) -> NDArray:
        return np.asarray(self.copy())

    def __repr__(self) -> str:
        return f"{type(self).__name__}(shape={self.shape})"


class CSRMatrix(sp.sparse.csr_matrix, Matrix):
    """Sparse matrix in CSR format, a ``scipy.sparse.csr_matrix``."""

    def __init__(self, *args, **kwargs):
        _check_sparse_ndim(args)
        super(sp.sparse.csr_matrix, self).__init__(*args, **kwargs)

    @property
    def T(self) -> CSCMatrix:
        """Transpose of the matrix. It will be an instance of the
        :py:class:`CSCMatrix`.

        """
        return CSCMatrix(self.transpose())

    def dot(self, x: ArrayLike) -> NDArray | Matrix:
        """Dot product operator for the matrix.

        Parameters
        ----------
        x
            Give vector or matrix.

        Returns
        -------
        NDArray | Matrix
            Results of the dot product. If the result is two dimensional it will
            be an instance of the :py:class:`Matrix` class.

        """
        result = super(sp.sparse.csr_matrix, self).dot(x)
        if result.ndim == 1:
            return result
        return asmatrix(result)

    def scale_rows(self, x: ArrayLike) -> CSRMatrix:
        x = np.asarray(x)
        return CSRMatrix(sp.sparse.spdiags(x, 0, len(x), len(x)) * self)

    def scale_cols(self, x: ArrayLike) -> CSRMatrix:
        x = np.asarray(x)
        result = self.copy()
        result.data *= x[result.indices]
        return CSRMatrix(result)

    def solve(self, x: ArrayLike, method: str = "", **kwargs) -> NDArray:
        x = np.asarray(x)
        if method == "":
            result = sp.sparse.linalg.spsolve(self, x, **kwargs)
        elif method == "cg":
            result, info = sp.sparse.linalg.cg(self, x, **kwargs)
            if info != 0:
                raise RuntimeError(
                    f"CG convergence not achieved. with {info=:}"
                )
        else:
            raise ValueError(f"{method=:} is not supported.")
        return result

    def to_numpy(self) -> NDArray:
        return self.toarray()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(shape={self.shape})"


class CSCMatrix(sp.sparse.csc_matrix, Matrix):
    """Sparse matrix in CSC format, a ``scipy.sparse.csc_matrix``."""

    def __init__(self, *args, **kwargs):
        _check_sparse_ndim(args)
        super(sp.sparse.csc_matrix, self).__init__(*args, **kwargs)

    @property
    def T(self) -> CSRMatrix:
        """Transpose of the matrix. It will be an instance of the
        :py:class:`CSRMatrix`.

        """
        return CSRMatrix(self.transpose())

    def dot(self, x: ArrayLike) -> NDArray | Matrix:
        """Dot product operator for the matrix.

        Parameters
        ----------
        x
            Give vector or matrix.

        Returns
        -------
        NDArray | Matrix
            Results of the dot product. If the result is two dimensional it will
            be an instance of the :py:class:`Matrix` class.

        """
        result = super(sp.sparse.csc_matrix, self).dot(x)
        if result.ndim == 1:
            return result
        return asmatrix(result)

    def scale_rows(self, x: ArrayLike) -> CSCMatrix:
        x = np.asarray(x)
        result = self.copy()
        result.data *= x[result.indices]
        return CSCMatrix(result)

    def scale_cols(self, x: ArrayLike) -> CSCMatrix:
        x = np.asarray(x)
        return CSCMatrix(self * sp.sparse.spdiags(x, 0, len(x), len(x)))

    def solve(self, x: ArrayLike, method: str = "", **kwargs) -> NDArray:
        x = np.asarray(x)
        if method == "":
            result = sp.sparse.linalg.spsolve(self, x, **kwargs)
        elif method == "cg":
            result, info = sp.sparse.linalg.cg(self, x, **kwargs)
            if info != 0:
                raise RuntimeError(
                    f"CG convergence not achieved. with {info=:}"
                )
        else:
            raise ValueError(f"{method=:} is not supported.")
        return result

    def to_numpy(self) -> NDArray:
        return self.toarray()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(shape={self.shape})"


matrix_classes: tuple[type, ...] = (
    NumpyMatrix,
    CSCMatrix,
    CSRMatrix,
)
"""A collection of all matrix classes.

:meta hide-value:

"""

matrix_class_dict: dict[type, type[Matrix]] = {
    np.ndarray: NumpyMatrix,
    sp.sparse.csc_matrix: CSCMatrix,
    sp.sparse.csr_matrix: CSRMatrix,
    sp.sparse.csc_array: CSCMatrix,
    sp.sparse.csr_array: CSRMatrix,
}
"""Matrix classes organize in a dictionary, with key as the type of the data
and value as the matrix class it is converted to.

:meta hide-value:

"""


def asmatrix(data: Any) -> Matrix:
    """Convert data into an instance of the matrix class based on its type.

    Parameters
    ----------
    data
        Given data, it should be compatible with the matrix classes. If data is
        an instance of :py:class:`Matrix` already, it will be returned as it is.
        A numpy array is converted to :py:class:`NumpyMatrix`, a scipy
        ``csc_matrix`` or ``csc_array`` to :py:class:`CSCMatrix`, and a scipy
        ``csr_matrix`` or ``csr_array`` to :py:class:`CSRMatrix`.

    Raises
    ------
    TypeError
        Raised when the type of the data is not compatible with the matrix
        classes.
    ValueError
        Raised when the data is not two dimensional.

    Returns
    -------
    Matrix
        The converted matrix.

    """
    if isinstance(data, matrix_classes):
        return data
    if type(data) not in matrix_class_dict:
        raise TypeError(f"Cannot convert {type(data)} to a matrix.")
    return matrix_class_dict[type(data)](data)
