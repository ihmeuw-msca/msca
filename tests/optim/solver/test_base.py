from msca.optim.solver import IPSolver, NTCGSolver, NTSolver, Solver


def test_solver_base() -> None:
    for solver_class in [NTSolver, NTCGSolver, IPSolver]:
        assert issubclass(solver_class, Solver)

    solver = Solver(fun=abs, grad=min, hess=max)
    assert (solver.fun, solver.grad, solver.hess) == (abs, min, max)


def test_print_progress(capsys) -> None:
    solver = Solver(None, None, None)
    solver._print_header()
    solver._print_progress(3, 1.5, 0.25, 0.125, 1.0)
    solver._print_progress(4, 1.5, 0.25, 0.125, 1.0, "m=1.00e-01")
    assert capsys.readouterr().out.splitlines() == [
        "Solver:",
        "niter=  3, fun=1.50e+00, gnorm=2.50e-01, xdiff=1.25e-01, step=1.00e+00",
        (
            "niter=  4, fun=1.50e+00, gnorm=2.50e-01, xdiff=1.25e-01, "
            "step=1.00e+00, m=1.00e-01"
        ),
    ]
