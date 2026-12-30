from importlib.metadata import version

import msca


def test_version() -> None:
    assert msca.__version__ == version("msca")


def test_exports() -> None:
    from msca.integrate import build_integration_weights
    from msca.integrate.integration_weights import (
        build_integration_weights as build_integration_weights_deep,
    )
    from msca.linalg import (
        CSCMatrix,
        CSRMatrix,
        Matrix,
        NumpyMatrix,
        asmatrix,
        matrix,
    )
    from msca.optim import IPSolver, NTCGSolver, NTSolver, solver

    assert build_integration_weights is build_integration_weights_deep
    assert asmatrix is matrix.asmatrix
    assert Matrix is matrix.Matrix
    assert NumpyMatrix is matrix.NumpyMatrix
    assert CSCMatrix is matrix.CSCMatrix
    assert CSRMatrix is matrix.CSRMatrix
    assert IPSolver is solver.IPSolver
    assert NTCGSolver is solver.NTCGSolver
    assert NTSolver is solver.NTSolver
