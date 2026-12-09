"""Tests of the road and the squeeze flow under the nozzle face (Chapter 5)."""
import numpy as np
import pytest

from meltprint import CarreauYasuda, PowerLaw
from meltprint.road import (road_area, road_width, road_regime, radial_pressure, squeeze_pressure, back_pressure,
                            face_force, squeeze_newtonian, stefan_force, stefan_force_power_law)
from meltprint.reference import hele_shaw_nozzle

PLA = CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6, T_ref=210.0, E_R=10000.0)


def test_obround_area_and_regimes():
    A, h = road_area(5e-9, 0.0625), 0.2e-3
    w = road_width(A, h)
    assert (w - h) * h + np.pi * h**2 / 4 == pytest.approx(A, rel=1e-12)
    assert road_regime(A, 0.35e-3, 1e-3) == "round"
    assert road_regime(A, 0.2e-3, 1e-3) == "pressed"
    assert road_regime(A, 0.04e-3, 1e-3) == "leaks"


def test_newtonian_back_pressure_matches_log_law():
    pb = back_pressure(5e-9, 0.1e-3, 0.2e-3, 0.5e-3, PowerLaw(m=200.0, n=1.0))
    assert pb == pytest.approx(squeeze_newtonian(5e-9, 0.1e-3, 0.2e-3, 0.5e-3, 200.0), rel=1e-8)


@pytest.mark.parametrize("n", [1.0, 0.35])
def test_stefan_squeeze_film_second_order(n):
    R, h, hd, m = 0.5e-3, 0.1e-3, 1e-3, 500.0
    exact = stefan_force(R, h, hd, m) if n == 1.0 else stefan_force_power_law(R, h, hd, m, n)
    if n == 1.0:
        assert stefan_force_power_law(R, h, hd, m, 1.0) == pytest.approx(exact, rel=1e-12)
    errs = []
    for nr in (201, 401):
        r = np.geomspace(1e-3 * R, R, nr)
        errs.append(abs(face_force(r, radial_pressure(r, hd * r / 2, h, PowerLaw(m=m, n=n)), r[0]) / exact - 1))
    assert errs[1] < 2e-4 and 3.5 < errs[0] / errs[1] < 4.5


def test_back_pressure_grows_as_the_gap_closes():
    p = [back_pressure(5e-9, h, fluid=PLA, T=210.0) for h in (0.2e-3, 0.1e-3, 0.05e-3)]
    assert p[0] < p[1] < p[2]
    r, pr = squeeze_pressure(5e-9, 0.1e-3, 0.2e-3, 0.5e-3, PLA, 210.0)
    assert pr[-1] == 0.0 and np.all(np.diff(pr) <= 0)


def test_hele_shaw_at_rest_and_moving():
    Q, h, mu = 5e-9, 0.1e-3, 200.0
    bound = squeeze_newtonian(Q, h, 0.2e-3, 0.5e-3, mu)
    p0 = hele_shaw_nozzle(Q, h, 0.0, mu, N=40)[4]
    assert p0 == pytest.approx(bound, rel=5e-3)
    slow = hele_shaw_nozzle(Q, h, 0.01, mu, N=40)[4]            # Lambda = 0.31: face full of melt
    fast = hele_shaw_nozzle(Q, h, 0.125, mu, N=40)[4]           # Lambda = 3.93: dry region ahead
    assert slow / p0 > 0.99
    assert 0.3 < fast / p0 < 0.45
