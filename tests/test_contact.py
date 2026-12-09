"""Tests of contact melting at the bottom of the hot end (Chapter 3)."""
import numpy as np
import pytest

from meltprint import CarreauYasuda, PowerLaw
from meltprint.contact import (contact_force, core_state, film_force_newtonian, film_pressure, film_thickness,
                               slit_flux, slit_gradient, slit_gradient_power_law)
from meltprint.heating import Rod, melting_limit

PLA = CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6, T_ref=210.0, E_R=10000.0)
ALPHA = 0.13 / (1240.0 * 1800.0)
RF, RE = 0.875e-3, 0.2e-3
ROD = Rod()


def test_newtonian_slit():
    mu, b, G = 30.0, 20e-6, 1e10
    assert float(slit_flux(G, b, PowerLaw(m=mu, n=1.0))) == pytest.approx(G * (2 * b) ** 3 / (12 * mu), rel=1e-10)


def test_slit_gradient_matches_power_law_and_inverts_flux():
    pl = PowerLaw(m=8000.0, n=0.35)
    q = np.logspace(-9, -4, 11)
    assert np.allclose(slit_gradient(q, 15e-6, pl), slit_gradient_power_law(q, 15e-6, pl), rtol=1e-9)
    G = slit_gradient(q, 15e-6, PLA, 190.0)
    assert np.allclose(slit_flux(G, 15e-6, PLA, 190.0), q, rtol=1e-12)


def test_core_vanishes_below_the_melting_limit():
    Qm = melting_limit(210.0, alpha=ALPHA)
    assert core_state(0.99 * Qm, 210.0, alpha=ALPHA, rod=ROD) == (0.0, 170.0)
    xs, Tc = core_state(10e-9, 210.0, alpha=ALPHA, rod=ROD)
    assert xs == pytest.approx(0.508, abs=1e-3)
    assert Tc == pytest.approx(160.0, abs=0.05)


def test_film_thickness_balance():
    U, d = 4e-3, film_thickness(4e-3, 210.0, 150.0)
    assert 0.13 * 40.0 / d == pytest.approx(1240.0 * U * 1800.0 * 20.0, rel=1e-12)


def test_film_pressure_newtonian_second_order():
    mu, U, d, Rs = 50.0, 10e-9 / (np.pi * RF**2), 30e-6, 0.6e-3
    exact = film_force_newtonian(U, d, RF, Rs, RE, mu)
    errs = []
    for nr in (101, 201):
        r, P = film_pressure(Rs, U, d, RF, RE, PowerLaw(m=mu, n=1.0), 210.0, n_r=nr)
        f = P * 2 * np.pi * r**2
        F = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(np.log(r))) + P[-1] * np.pi * (RF**2 - Rs**2)
        errs.append(abs(F / exact - 1))
    assert errs[1] < 1e-5
    assert np.log2(errs[0] / errs[1]) == pytest.approx(2.0, abs=0.05)


def test_chapter3_force():
    F, st = contact_force(10e-9, 210.0, PLA, rod=ROD)
    assert F == pytest.approx(14.25, abs=0.01)
    assert st["delta"] * 1e6 == pytest.approx(56.31, abs=0.01)
    Qm = melting_limit(210.0, alpha=ALPHA)
    below = contact_force(0.999 * Qm, 210.0, PLA, rod=ROD)[0]
    above = contact_force(1.001 * Qm, 210.0, PLA, rod=ROD)[0]
    assert abs(above - below) < 0.01


def test_core_state_when_no_part_has_melted():
    """With a poor contact the wall itself can stay below T*: the whole section is the core."""
    rod = Rod(0.5)
    xs, T_core = core_state(30e-9, 210.0, rod=rod)
    assert xs == 1.0
    assert 25.0 < T_core < 170.0
    assert T_core == pytest.approx(25.0 + 185.0 * float(rod.mean(np.pi * 5.824e-8 * 15e-3 / 30e-9)), abs=0.05)
