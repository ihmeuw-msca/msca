from functools import partial

import numpy as np
import pytest

from msca.c2fun import c2fun_dict


def ad_dfun(fun, x, eps=1e-16):
    return fun(x + eps * 1j).imag / eps


def pos_x():
    np.random.seed(123)
    return 0.1 + 0.8 * np.random.rand(10)


def x():
    np.random.seed(123)
    return np.random.randn(10)


@pytest.mark.parametrize(
    ("name", "x"),
    [
        ("identity", x()),
        ("exp", x()),
        ("log", pos_x()),
        ("expit", x()),
        ("logit", pos_x()),
    ],
)
def test_c2fun(name, x):
    fun = c2fun_dict[name]
    assert np.allclose(fun(x, order=1), ad_dfun(partial(fun, order=0), x))
    assert np.allclose(fun(x, order=2), ad_dfun(partial(fun, order=1), x))
    assert np.allclose(x, fun.inv(fun(x)))


@pytest.mark.parametrize(("name", "x"), [("logerfc", x())])
def test_logerfc(name, x):
    fun = c2fun_dict[name]
    assert np.allclose(fun(x, order=1), ad_dfun(partial(fun, order=0), x))
    assert np.allclose(fun(x, order=2), ad_dfun(partial(fun, order=1), x))


@pytest.mark.parametrize("name", list(c2fun_dict))
def test_call_order(name):
    fun = c2fun_dict[name]
    z = pos_x()
    assert np.allclose(fun(z), fun.fun(z))
    assert np.allclose(fun(z, order=0), fun.fun(z))
    assert np.allclose(fun(z, order=1), fun.dfun(z))
    assert np.allclose(fun(z, order=2), fun.d2fun(z))


@pytest.mark.parametrize("name", list(c2fun_dict))
@pytest.mark.parametrize("order", [-1, 3])
def test_call_order_failure(name, order):
    with pytest.raises(ValueError, match="Order has to be selected"):
        c2fun_dict[name](pos_x(), order=order)


@pytest.mark.parametrize("name", list(c2fun_dict))
def test_repr(name):
    fun = c2fun_dict[name]
    assert repr(fun) == f"{type(fun).__name__}()"


def test_logerfc_inv():
    with pytest.raises(NotImplementedError):
        _ = c2fun_dict["logerfc"].inv
