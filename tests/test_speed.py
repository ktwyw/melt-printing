"""Tests of the speed limits (Chapter 4)."""
import numpy as np
import pytest

from meltprint import CarreauYasuda
from meltprint.speed import Filament, HotEnd, Drive, euler_load, flow_limits, print_speed, _root_log
from meltprint.reference import buckling_load_fd

PLA = Filament("PLA", CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6, T_ref=210.0, E_R=10000.0))


def test_euler_load_scaling():
    P = euler_load(3.5e9, 1.75e-3, 10e-3, 0.5)
    assert P == pytest.approx(636.1358546945788, rel=1e-12)
    assert euler_load(3.5e9, 1.75e-3, 20e-3, 0.5) == pytest.approx(P / 4)
    assert euler_load(3.5e9, 3.5e-3, 10e-3, 0.5) == pytest.approx(16 * P)


@pytest.mark.parametrize("ends,K", [("clamped-clamped", 0.5), ("pinned-pinned", 1.0), ("clamped-pinned", 0.69915566)])
def test_buckling_fd_converges_to_euler(ends, K):
    exact = euler_load(3.5e9, 1.75e-3, 10e-3, K)
    e1 = abs(buckling_load_fd(3.5e9, 1.75e-3, 10e-3, ends, 50)[0] / exact - 1)
    e2 = abs(buckling_load_fd(3.5e9, 1.75e-3, 10e-3, ends, 100)[0] / exact - 1)
    assert e2 < 1e-3
    assert 3.0 < e1 / e2 < 5.5


def test_buckling_mode_shapes():
    _, x, w = buckling_load_fd(1.0, 1.0, 1.0, "pinned-pinned", 200)
    assert np.max(np.abs(np.abs(w) - np.sin(np.pi * x))) < 1e-3
    _, x, w = buckling_load_fd(1.0, 1.0, 1.0, "clamped-clamped", 200)
    w = w / w[100]
    assert np.max(np.abs(w - 0.5 * (1 - np.cos(2 * np.pi * x)))) < 1e-3


def test_root_log_brackets_and_converges():
    f = lambda x: np.exp(x) ** 3 - 8.0
    assert _root_log(f, np.log(0.1), np.log(100.0), 1e-10) == pytest.approx(2.0, rel=1e-8)
    assert _root_log(f, np.log(3.0), np.log(100.0), 1e-10) == 0.0
    assert _root_log(f, np.log(0.1), np.log(1.0), 1e-10) == np.inf


def test_limits_pla_210():
    lim = flow_limits(PLA, HotEnd(), Drive())
    assert lim.cause == "gear" and lim.binding == "melting"
    assert lim.Q_melt == pytest.approx(7.926e-9, rel=1e-3)
    assert lim.Q_force == pytest.approx(11.50e-9, rel=2e-3)
    assert lim.Q_max == lim.Q_melt


def test_print_speed():
    assert print_speed(8e-9) == pytest.approx(0.1)
