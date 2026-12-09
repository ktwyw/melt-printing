"""Tests of the melt models."""
import numpy as np
import pytest

from meltprint import CarreauYasuda, PowerLaw, arrhenius_shift

PLA = CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6, T_ref=210.0, E_R=10000.0)


def test_shift_is_one_at_reference_and_falls_with_temperature():
    assert arrhenius_shift(210.0, 210.0, 10000.0) == pytest.approx(1.0)
    assert arrhenius_shift(230.0, 210.0, 10000.0) < 1.0 < arrhenius_shift(190.0, 210.0, 10000.0)
    assert float(PLA.shift(190.0)) == pytest.approx(2.444, abs=1e-3)


def test_carreau_yasuda_limits():
    assert float(PLA.viscosity(1e-9)) == pytest.approx(2000.0, rel=1e-6)
    pl = PLA.power_law_at(1e6)
    assert pl.n == pytest.approx(0.30, abs=2e-3)


def test_inverse_flow_curves():
    for T in (190.0, 210.0, 250.0):
        gd = np.logspace(-2, 4, 25)
        tau = PLA.viscosity(gd, T) * gd
        assert np.allclose(PLA.shear_rate(tau, T), gd, rtol=1e-9)
    pl = PowerLaw(m=1.0e4, n=0.4, T_ref=210.0, E_R=10000.0)
    gd = np.logspace(0, 4, 9)
    assert np.allclose(pl.shear_rate(pl.viscosity(gd, 230.0) * gd, 230.0), gd, rtol=1e-12)


def test_time_temperature_superposition():
    gd, T = 300.0, 230.0
    aT = float(PLA.shift(T))
    assert float(PLA.viscosity(gd, T)) == pytest.approx(aT * float(PLA.viscosity(aT * gd)), rel=1e-12)


def test_invalid_index():
    with pytest.raises(ValueError):
        PowerLaw(m=1.0, n=1.5)


def test_cross_wlf_limits_and_inverse():
    """Chapter 10: Newtonian plateau eta0(T), power-law branch of index n, and the inverse flow curve."""
    from meltprint.rheology import CrossWLF
    m = CrossWLF(D1=7.5e12, A1=31.8, A2=51.6, T_star=111.85, tau_star=4.93e5, n=0.131)
    e0 = m.eta0(250.0)
    assert abs(e0 - 7.5e12 * np.exp(-31.8 * 138.15 / (51.6 + 138.15))) < 1e-9 * e0
    assert abs(m.viscosity(1e-6, 250.0) / e0 - 1) < 1e-6
    g = np.array([1e5, 1e6])
    slope = np.diff(np.log(m.viscosity(g, 250.0))) / np.diff(np.log(g))
    assert abs(slope[0] - (m.n - 1)) < 0.02
    gd = np.logspace(-2, 5, 15)
    for T in (250.0, 290.0):
        tau = m.viscosity(gd, T) * gd
        assert np.allclose(m.shear_rate(tau, T), gd, rtol=1e-9)
    assert m.shear_rate(0.0, 250.0) == 0.0


def test_cross_wlf_in_the_nozzle_matches_a_power_law_far_into_thinning():
    """With tau_star tiny the Cross model is a power law with m = eta0^n tau_star^(1-n)."""
    from meltprint.rheology import CrossWLF, PowerLaw
    from meltprint.nozzle import Nozzle
    m = CrossWLF(D1=1e4, A1=0.0, A2=51.6, T_star=200.0, tau_star=1.0, n=0.4)
    pl = PowerLaw(m=1e4 ** 0.4 * 1.0 ** 0.6, n=0.4, T_ref=200.0)
    nz = Nozzle()
    assert abs(nz.pressure(5e-9, m, 200.0) / nz.pressure(5e-9, pl, 200.0) - 1) < 1e-3
