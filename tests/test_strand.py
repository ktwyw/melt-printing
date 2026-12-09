"""Tests of swell and drawing of the strand (Chapter 6)."""
import pytest

from meltprint import CarreauYasuda, PowerLaw
from meltprint.strand import (tanner_swell, swell_ratio, integrate_strand, draw_strand, draw_newtonian,
                              draw_power_law)

PLA = CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6, T_ref=210.0, E_R=10000.0)


def test_tanner_limits():
    assert tanner_swell(0.0) == pytest.approx(1.1)
    assert tanner_swell(10.0) == pytest.approx(0.1 + 51.0 ** (1 / 6))


def test_swell_rises_with_flow_and_falls_with_temperature():
    b2 = float(swell_ratio(2e-9, 0.2e-3, PLA, 210.0)[0])
    assert b2 == pytest.approx(1.259, abs=1e-3)
    assert float(swell_ratio(5e-9, 0.2e-3, PLA, 210.0)[0]) > b2 > float(swell_ratio(2e-9, 0.2e-3, PLA, 230.0)[0])


@pytest.mark.parametrize("fluid,closed", [
    (PowerLaw(m=200.0, n=1.0), lambda Q, u0, D, L: draw_newtonian(Q, u0, D, L, 200.0)[0]),
    (PowerLaw(m=5000.0, n=0.35), lambda Q, u0, D, L: draw_power_law(Q, u0, D, L, 5000.0, 0.35)[0]),
])
def test_drawing_matches_closed_forms(fluid, closed):
    Q, u0, D, L = 2e-9, 0.01, 3.0, 10e-3
    F = closed(Q, u0, D, L)
    e1 = abs(integrate_strand(F, Q, u0, 210.0, L, fluid, n_steps=50)[1][-1] / (D * u0) - 1)
    e2 = abs(integrate_strand(F, Q, u0, 210.0, L, fluid, n_steps=100)[1][-1] / (D * u0) - 1)
    assert 12 < e1 / e2 < 20                        # fourth order
    assert draw_strand(Q, u0, D, L, fluid, 210.0)[0] == pytest.approx(F, rel=1e-9)


def test_cooling_raises_the_tension():
    F0, z, u, T = draw_strand(2e-9, 0.01, 2.8, 10e-3, PLA, 210.0)
    F1, z, u1, T1 = draw_strand(2e-9, 0.01, 2.8, 10e-3, PLA, 210.0, h_c=100.0)
    assert F1 > 1.5 * F0 and T1[-1] < 175.0
    assert u1[-1] == pytest.approx(2.8 * 0.01, rel=1e-8)
