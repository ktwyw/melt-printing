"""Tests of tube and cone flow and of the nozzle (Chapter 1)."""
import numpy as np
import pytest

from meltprint import (CarreauYasuda, Nozzle, PowerLaw, capillary_drop, capillary_drop_power_law, cone_drop,
                       cone_drop_power_law, rate_function, tube_flux, velocity, velocity_power_law, wall_stress,
                       wall_stress_power_law)

PLA = CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6, T_ref=210.0, E_R=10000.0)
NOZ = Nozzle()
Q = 5e-9


def test_newtonian_poiseuille():
    mu, R, L = 100.0, 0.2e-3, 0.6e-3
    fluid = PowerLaw(m=mu, n=1.0)
    assert float(capillary_drop_power_law(Q, R, L, fluid)) == pytest.approx(8 * mu * Q * L / (np.pi * R**4), rel=1e-12)
    assert float(capillary_drop(Q, R, L, fluid)) == pytest.approx(8 * mu * Q * L / (np.pi * R**4), rel=1e-8)


def test_rabinowitsch_matches_power_law_closed_form():
    pl = PowerLaw(m=1.2e4, n=0.38)
    tw = float(wall_stress_power_law(Q, NOZ.Re, pl))
    assert float(rate_function(tw, pl)) * np.pi * NOZ.Re**3 == pytest.approx(Q, rel=1e-8)
    assert float(wall_stress(Q, NOZ.Re, pl)) == pytest.approx(tw, rel=1e-8)


def test_cone_quadrature_matches_closed_form():
    pl = PowerLaw(m=1.2e4, n=0.38)
    a = float(cone_drop(Q, NOZ.Re, NOZ.R0, NOZ.beta, pl))
    b = float(cone_drop_power_law(Q, NOZ.Re, NOZ.R0, NOZ.beta, pl))
    assert a == pytest.approx(b, rel=1e-8)


def test_tube_flux_inverts_wall_stress():
    tw = float(wall_stress(Q, NOZ.Re, PLA))
    assert float(tube_flux(2 * tw / NOZ.Re, NOZ.Re, PLA)) == pytest.approx(Q, rel=1e-9)


def test_chapter1_numbers():
    cap, cone = (float(x) for x in NOZ.drops(Q, PLA))
    assert cap / 1e6 == pytest.approx(1.00, abs=0.005)
    assert cone / (cap + cone) == pytest.approx(0.11, abs=0.005)
    assert float(NOZ.force(Q, PLA)) == pytest.approx(2.69, abs=0.005)
    assert float(NOZ.force(Q, PLA, 190.0)) == pytest.approx(3.82, abs=0.005)
    assert float(PLA.shear_rate(wall_stress(Q, NOZ.Re, PLA))) == pytest.approx(1096, abs=1)


def test_velocity_profiles():
    pl = PowerLaw(m=1.0e4, n=0.5)
    xi = np.linspace(0, 1, 101)
    U = Q / (np.pi * NOZ.Re**2)
    num = velocity(xi, Q, NOZ.Re, pl)
    assert np.allclose(num, velocity_power_law(xi, Q, NOZ.Re, 0.5), rtol=2e-4, atol=1e-6 * U)
    assert float(velocity(0.0, Q, NOZ.Re, PLA)) / U == pytest.approx(1.614, abs=1e-3)


def test_nozzle_geometry_checks():
    with pytest.raises(ValueError):
        Nozzle(D=3e-3)
    with pytest.raises(ValueError):
        Nozzle(beta_deg=95.0)
    assert Nozzle().cone_length == pytest.approx(0.8e-3 / np.tan(np.radians(59.0)))


def test_zero_flow_gives_zero_wall_stress():
    m = CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6)
    tau = wall_stress(np.array([0.0, 5e-9]), 0.2e-3, m)
    assert tau[0] == 0.0 and tau[1] > 0.0
