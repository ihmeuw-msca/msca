from msca.optim.line_search import backtrack


# backtrack is the loop shared by armijo_line_search and the solvers: it
# only sees the norms, and evaluates the next point before the current one.
def test_backtrack() -> None:
    calls = []

    def norm_next(step):
        calls.append(step)
        return abs(1.0 - 3.0 * step)

    def norm_curr():
        calls.append("curr")
        return 1.0

    step = backtrack(norm_next, norm_curr, step_scale=0.5)
    # 1.0 is rejected (norm 2), 0.5 is accepted (norm 0.5)
    assert step == 0.5
    assert calls == [1.0, "curr", 0.5]

    # the lower bound stops the search before the condition holds
    assert backtrack(lambda step: 2.0, lambda: 1.0, step_lb=0.5) > 0.5
    assert backtrack(lambda step: 2.0, lambda: 1.0, step_lb=0.5) * 0.9 < 0.5
