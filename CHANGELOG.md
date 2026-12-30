# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `NTCGSolver.minimize` accepts a line search function and a preconditioner
  builder object, in addition to their names.
- `msca.optim.line_search.backtrack`, the step-shrinking loop under
  `armijo_line_search` and the solvers.

### Changed

- **Breaking:** the three solvers use the same names for their common
  options. In `NTSolver.minimize` and `IPSolver.minimize`, `max_iter` is now
  `maxiter`, and `a_init`, `a_const`, `a_scale` and `a_lb` are replaced by
  `line_search_options` with the keys `step_init`, `step_const`,
  `step_scale` and `step_lb`, as in `NTCGSolver.minimize`. The old names
  raise `TypeError`.
- Type annotations describe the interfaces more clearly: the solver
  callables and the `hess` field of the results, and the `Matrix` methods
  (`dot` and `T` are now part of the abstract class, and `solve` declares
  `method`).
- The three solvers share a base class, `msca.optim.solver.Solver`, for the
  problem functions and the progress output, and one step-size search,
  `backtrack`, instead of each having its own copy. Results are unchanged.

### Fixed

- The preconditioner from `LBFGSPreconBuilder` can be applied to a matrix,
  not only to a vector, with every supported scipy version.

## [0.6.1] - 2026-12-30

### Added

- `asmatrix` accepts scipy sparse arrays: a `csc_array` is converted to
  `CSCMatrix` and a `csr_array` to `CSRMatrix`.
- `msca.__version__`.
- Shorter imports: `Matrix`, `NumpyMatrix`, `CSRMatrix`, `CSCMatrix` and
  `asmatrix` from `msca.linalg`, `build_integration_weights` from
  `msca.integrate`, and `IPSolver`, `NTCGSolver` and `NTSolver` from
  `msca.optim`. The longer import paths still work.
- Documentation: a quick start page, API pages for `msca.integrate`,
  `msca.metrics`, `msca.optim.line_search` and `msca.optim.precon`,
  `NTCGSolver` on the solver page, and a README with an overview and an
  example.

### Changed

- The documentation site uses the Catppuccin color scheme (Latte in light
  mode, Macchiato in dark mode), for all versions.
- Minimum versions of the dependencies are declared: numpy 2.0, scipy 1.14,
  pandas 2.2.2, pydantic 2.6 and scikit-learn 1.5. They are tested in CI.

### Fixed

- `NumpyMatrix` methods `ravel`, `flatten`, `reshape`, `diagonal`, `take`,
  `compress` and `repeat`, and numpy functions such as `np.dot` and
  `np.ravel`, returned a `NumpyMatrix` that was not two dimensional. They now
  return a plain numpy array unless the result is two dimensional.
- `CSRMatrix` and `CSCMatrix` raise `ValueError` for a sparse array that is
  not two dimensional.
- A model field of type `UniqueSeq` without an item type failed to build
  with older versions of pydantic, such as 2.9.
- Grouped metrics in `Metric.eval` and `Metric.eval_skill` raised a
  `DeprecationWarning` with pandas 2.2.
- `IPSolver.minimize` raised `AttributeError` when the hessian was dense and
  the constraint matrix sparse, or the reverse. The two can now be dense or
  sparse independently; a mixed pair is solved as a dense system.

## [0.6.0] - 2026-12-30

### Added

- Support for Python 3.13 and 3.14.
- Version menu in the sidebar of the documentation site.
- `docs` workflow that can be started by hand to rebuild the documentation
  site without a release.

### Changed

- `UniqueSeq` is reworked and is no longer a subclass of `tuple`:
  - it supports the set operators `|`, `&`, `-` and `^`, which keep the
    order of the items and need a `UniqueSeq` on both sides; `a | [4]` now
    raises `TypeError` and the `union` method is removed;
  - an instance is equal only to another `UniqueSeq` with the same items in
    the same order, never to a tuple;
  - the ordering operators `<`, `<=`, `>` and `>=` are removed and raise
    `TypeError`;
  - indexing with a slice returns a `UniqueSeq`, and `str` gives the same
    text as `repr`;
  - as a pydantic field, the items of a `UniqueSeq` instance are validated.
- `msca` is now a pure Python package, released as one wheel for all
  platforms plus the source distribution. Installing no longer needs a C
  compiler on any platform.
- `build_integration_weights` builds its indices with numpy instead of a
  Cython extension; the results are unchanged.
- The documentation site builds the latest patch release of every minor
  series found in the git tags; `docs/meta.toml` is removed.
- CI checks the code with ruff and runs the tests on Python 3.11 to 3.14
  with warnings as errors.

### Removed

- The Cython extension `msca.integrate.cython_utils` and its build files
  (`setup.py`, `MANIFEST.in`).

## [0.5.2] - 2026-12-29

### Fixed

- `build_integration_weights` returned zero weights when `grid_points` was an
  integer array; inputs are now converted to float (#38).
- `build_integration_weights` silently wrapped around or raised a bare
  `IndexError` for intervals outside the grid; inputs are now validated and
  a `ValueError` names the offending rows (#38).
- `NumpyMatrix.solve(method="cg")` raised `AttributeError`; it now uses
  `scipy.sparse.linalg.cg` (#39).
- `solve(method="cg")` on all matrix classes now raises `RuntimeError` for
  any non-zero `info` from CG, not only positive values (#39).
- `NTCGSolver.minimize` no longer modifies the `cg_options` dict passed by
  the caller (#40).
- `NTSolver`, `NTCGSolver` and `IPSolver` reported `success=False` with
  `max_iter=0` (`maxiter=0`) even when the starting point already satisfied
  the tolerance (#40).

### Changed

- `build_integration_weights` raises `ValueError` for inputs with
  incompatible shapes, non-finite values, `grid_points` that are not
  strictly increasing, intervals with `lb > ub` and intervals that extend
  beyond the grid. An interval with `lb == ub` is valid and contributes no
  entries (#38).
- `NumpyMatrix` and `asmatrix` raise `ValueError` for numpy arrays that are
  not two dimensional. Results of operations on a `NumpyMatrix` that are not
  two dimensional (`m @ v`, `m[0]`, `m.sum(axis=0)`) are plain numpy arrays
  or scalars instead of `NumpyMatrix` (#39).
- The solvers check convergence before the first iteration, so a solve that
  starts within `gtol` returns immediately with `niter=0` instead of taking
  one step (#40).
- CI runs on pull requests and on pushes to `main` and release branches.

## [0.5.1] - 2026-10-06

### Added

- Wheels for macOS (arm64 and x86_64) and Windows, in addition to Linux
  (#28).

### Fixed

- The Cython module in `msca.integrate` uses an explicit 64-bit integer type
  so that it works on Windows (#35).

## [0.5.0] - 2026-08-25

### Added

- `msca.modeling.effective_sample_size` for the effective sample size of
  cause-specific death rates (#27).

[Unreleased]: https://github.com/ihmeuw-msca/msca/compare/v0.6.1...HEAD
[0.6.1]: https://github.com/ihmeuw-msca/msca/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/ihmeuw-msca/msca/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/ihmeuw-msca/msca/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/ihmeuw-msca/msca/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/ihmeuw-msca/msca/compare/v0.4.2...v0.5.0
