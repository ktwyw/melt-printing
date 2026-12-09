"""Tests of the heating of the filament (Chapter 2)."""
import numpy as np
import pytest
from scipy.special import j0, j1, jn_zeros

from meltprint.heating import Rod, bessel_j, bessel_zeros, cup_temperature, melting_limit, rod_eigenvalues
from meltprint.reference import rod_fv

ALPHA = 0.13 / (1240.0 * 1800.0)


def test_bessel_functions_and_zeros_match_scipy():
    x = np.linspace(0, 400, 801)
    assert np.max(np.abs(bessel_j(0, x) - j0(x))) < 1e-13
    assert np.max(np.abs(bessel_j(1, x) - j1(x))) < 1e-13
    assert np.allclose(bessel_zeros(0, 50), jn_zeros(0, 50), atol=1e-11)
    assert np.allclose(bessel_zeros(1, 50), jn_zeros(1, 50), atol=1e-11)


def test_robin_eigenvalues():
    for Bi in (0.1, 1.0, 5.0, 50.0):
        lam = rod_eigenvalues(Bi, 20)
        assert np.max(np.abs(lam * j1(lam) - Bi * j0(lam))) < 1e-10
    assert rod_eigenvalues(1.0, 1)[0] == pytest.approx(1.2558, abs=1e-4)


def test_series_limits():
    rod = Rod()
    assert float(rod.centre(1e-3)) == pytest.approx(0.0, abs=1e-12)
    assert float(rod.mean(5.0)) == pytest.approx(1.0, abs=1e-12)
    assert float(rod.profile(np.array([1.0]), 0.3)[0]) == pytest.approx(1.0, abs=1e-12)
    # large Bi tends to perfect contact
    assert float(Rod(1e6).centre(0.3)) == pytest.approx(float(rod.centre(0.3)), abs=1e-5)


def test_short_time_expansion_of_the_mean():
    rod = Rod()
    for Fo in (1e-4, 1e-3):
        two = 4 * np.sqrt(Fo / np.pi) - Fo
        assert abs(float(rod.mean(Fo)) - two) < 0.3 * Fo ** 1.5


def test_finite_volumes_agree_at_second_order():
    for Bi in (np.inf, 5.0):
        rod = Rod(Bi)
        F = rod.fourier_for_centre(145 / 185)
        e1 = abs(rod_fv(F, Bi, N=40)[0] - float(rod.centre(F)))
        e2 = abs(rod_fv(F, Bi, N=80)[0] - float(rod.centre(F)))
        assert e2 < 3e-5
        assert np.log2(e1 / e2) == pytest.approx(2.0, abs=0.05)


def test_chapter2_numbers():
    assert melting_limit(210.0, alpha=ALPHA) * 1e9 == pytest.approx(7.93, abs=0.005)
    assert melting_limit(250.0, alpha=ALPHA) * 1e9 == pytest.approx(10.55, abs=0.005)
    assert melting_limit(210.0, alpha=ALPHA, Bi=5.0) * 1e9 == pytest.approx(5.61, abs=0.005)
    Q = melting_limit(210.0, alpha=ALPHA)
    assert float(cup_temperature(Q, 210.0, alpha=ALPHA)) == pytest.approx(192.7, abs=0.05)
    # proportional to the heated length, independent of the radius for perfect contact
    assert melting_limit(210.0, L=30e-3, alpha=ALPHA) == pytest.approx(2 * Q, rel=1e-10)


def test_mean_criterion_of_the_melting_limit():
    """The area-mean criterion: the mean temperature reaches theta at fourier_for_mean, and the mean is reached
    before the axis, so the mean criterion allows a larger flow."""
    rod = Rod(5.0)
    for theta in (0.3, 0.6, 0.9):
        Fo = rod.fourier_for_mean(theta)
        assert abs(rod.mean(Fo) - theta) < 1e-10
        assert Fo < rod.fourier_for_centre(theta)
    q_axis = melting_limit(230.0, T0=20.0, T_star=140.0, L=30e-3, alpha=6e-8)
    q_mean = melting_limit(230.0, T0=20.0, T_star=140.0, L=30e-3, alpha=6e-8, criterion="mean")
    assert q_mean > q_axis
    # at the mean-criterion limit the cup temperature is T_star
    assert abs(cup_temperature(q_mean, 230.0, T0=20.0, L=30e-3, alpha=6e-8) - 140.0) < 1e-6


def test_melting_limit_refuses_bad_inputs():
    with pytest.raises(ValueError):
        melting_limit(160.0, T_star=170.0)              # block colder than the melting temperature
    with pytest.raises(ValueError):
        melting_limit(210.0, criterion="core")
    with pytest.raises(ValueError):
        Rod().fourier_for_centre(1e-9)                  # below what the truncated series resolves
