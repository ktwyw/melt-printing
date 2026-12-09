"""Tests of the reference solutions used in the checks."""
import numpy as np
import pytest

from meltprint import CarreauYasuda, Nozzle, PowerLaw, rate_function, wall_stress
from meltprint.reference import cone_lubrication_ratio, rate_function_adaptive, tube_fv

PLA = CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6, T_ref=210.0, E_R=10000.0)
NOZ = Nozzle()


def test_adaptive_quadrature_agrees_with_simpson():
    tw = float(wall_stress(5e-9, NOZ.Re, PLA))
    assert rate_function_adaptive(tw, PLA) == pytest.approx(float(rate_function(tw, PLA)), rel=2e-9)


def test_finite_volume_newtonian_is_exact_poiseuille_at_second_order():
    mu, R, G = 50.0, 0.2e-3, 1e8
    fluid = PowerLaw(m=mu, n=1.0)
    exact = np.pi * G * R**4 / (8 * mu)
    e1 = abs(tube_fv(G, R, fluid, N=40) - exact) / exact
    e2 = abs(tube_fv(G, R, fluid, N=80) - exact) / exact
    assert e2 < 1e-3
    assert np.log2(e1 / e2) == pytest.approx(2.0, abs=0.1)


def test_finite_volume_carreau_yasuda():
    tw = float(wall_stress(5e-9, NOZ.Re, PLA))
    Q = tube_fv(2 * tw / NOZ.Re, NOZ.Re, PLA, N=160)
    assert Q == pytest.approx(5e-9, rel=1e-4)


def test_cone_ratio():
    assert cone_lubrication_ratio(np.radians(1.0)) == pytest.approx(1.0, abs=1e-3)
    assert cone_lubrication_ratio(np.radians(59.0)) == pytest.approx(3.286, abs=1e-3)
    r = [cone_lubrication_ratio(np.radians(b)) for b in (10, 30, 50, 70)]
    assert all(np.diff(r) > 0)
