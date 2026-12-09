"""Tests of the welding of layers (Chapter 8)."""
import numpy as np
import pytest

from meltprint.welding import wlf_shift, reptation_time, healing_isothermal, healing_integral, healing
from meltprint.reference import minor_chain_healing


def test_wlf_shift():
    assert wlf_shift(210.0) == pytest.approx(1.0)
    assert reptation_time(135.0) == pytest.approx(13.23, rel=2e-3)
    assert wlf_shift(60.0) == np.inf and wlf_shift(np.array([50.0, 210.0]))[1] == pytest.approx(1.0)


def test_isothermal_history_matches_eq_8_1():
    t = np.linspace(0.0, 5.0, 2001)
    T = np.full_like(t, 150.0)
    assert healing(t, T)[-1] == pytest.approx(healing_isothermal(5.0, reptation_time(150.0)), rel=1e-12)
    assert healing_integral(t, T)[-1] == pytest.approx(5.0 / reptation_time(150.0), rel=1e-12)


def test_monte_carlo_quarter_power_and_range():
    taus = np.array([1e-3, 1e-2])
    D, R = minor_chain_healing(taus, n_chains=20000, n_steps=1000)
    assert np.allclose(R, np.sqrt(8 * 2 * taus / np.pi**3), rtol=0.01)
    assert D[1] / D[0] == pytest.approx(10 ** 0.25, rel=0.01)
    assert D[0] / taus[0] ** 0.25 == pytest.approx(0.839, abs=0.006)


def test_monte_carlo_along_a_history_uses_the_equivalent_time():
    t = np.linspace(0.0, 1.0, 801)
    rate = 0.01 * np.exp(-3 * t)                     # 1/t_rep falling along the history
    D, _ = minor_chain_healing(None, rate=rate, t=t, n_chains=20000)
    I = np.sum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))
    Dref, _ = minor_chain_healing(np.array([I]), n_chains=20000, n_steps=800, seed=2)
    assert D[-1] == pytest.approx(Dref[0], abs=0.004)
