[![license](https://img.shields.io/pypi/l/msca)](https://github.com/ihmeuw-msca/msca/blob/main/LICENSE)
[![version](https://img.shields.io/pypi/v/msca)](https://pypi.org/project/msca)
[![build](https://img.shields.io/github/actions/workflow/status/ihmeuw-msca/msca/ci.yml?branch=main)](https://github.com/ihmeuw-msca/msca/actions)
[![docs](https://img.shields.io/badge/docs-here-green)](https://ihmeuw-msca.github.io/msca)
[![codecov](https://img.shields.io/codecov/c/github/ihmeuw-msca/msca)](https://codecov.io/gh/ihmeuw-msca/msca)

# Mathematical sciences and computational algorithms

`msca` is the shared numerical toolbox of the MSCA modeling packages, such as
[spxmod](https://github.com/ihmeuw-msca/spxmod) and
[kreg](https://github.com/ihmeuw-msca/kreg). It has no model of its own; it
provides the pieces the models are built on.

| Module | What it provides |
| --- | --- |
| `msca.linalg` | `Matrix` classes with one interface for dense and sparse matrices (`dot`, `scale_rows`, `scale_cols`, `solve`), and `asmatrix` |
| `msca.optim` | Newton (`NTSolver`), Newton-CG (`NTCGSolver`) and interior point (`IPSolver`) solvers, and the projection onto the capped simplex |
| `msca.integrate` | sparse integration weights that map intervals onto a grid |
| `msca.c2fun` | link functions with first and second derivatives and inverses |
| `msca.metrics` | weighted error metrics and skill scores over a data frame |
| `msca.modeling` | effective sample size for cause-specific death rates |
| `msca.collections` | `UniqueSeq`, an immutable sequence of unique items |

## Installation

`msca` requires Python 3.11 or later.

```bash
pip install msca
```

## Example

Minimize a quadratic function, without and with the constraints `x <= 0.2`.

```python
import numpy as np

from msca.linalg import asmatrix
from msca.optim import IPSolver, NTSolver

A = np.diag([1.0, 2.0, 3.0])
b = np.array([1.0, -1.0, 0.5])


def fun(x):
    return 0.5 * x @ A @ x - b @ x


def grad(x):
    return A @ x - b


def hess(x):
    return asmatrix(A)


result = NTSolver(fun, grad, hess).minimize(x0=np.zeros(3))
result.x  # [1.0, -0.5, 0.167]

solver = IPSolver(fun, grad, hess, cmat=asmatrix(np.eye(3)), cvec=np.full(3, 0.2))
result = solver.minimize(x0=np.zeros(3))
result.x  # [0.2, -0.5, 0.167]
```

More examples and the full reference are in the
[documentation](https://ihmeuw-msca.github.io/msca).

## Development

```bash
git clone https://github.com/ihmeuw-msca/msca.git
cd msca
pip install -e ".[test,docs]"
pytest tests
```

Changes are listed in the [changelog](CHANGELOG.md).
