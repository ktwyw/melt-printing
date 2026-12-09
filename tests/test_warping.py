"""Tests of warping (Chapter 9)."""
import numpy as np
import pytest

from meltprint.warping import misfit_strain, bilayer_curvature, layered_curvature, warp_deflection, holding_moment
from meltprint.reference import strip_fe


def test_bilayer_limits():
    assert bilayer_curvature(1e-3, 1.0, 1.0) == pytest.approx(6e-3 / 8)
    h1, h2 = 0.2, 0.6                                  # equal moduli: 6 eps h1 h2 / H^3
    assert bilayer_curvature(1e-3, h1, h2) == pytest.approx(6e-3 * h1 * h2 / (h1 + h2) ** 3, rel=1e-12)
    # swapping the layers with inverse modulus ratio gives the same magnitude
    assert bilayer_curvature(1.0, 1.0, 4.0, 10.0, 1.0) == pytest.approx(bilayer_curvature(1.0, 4.0, 1.0, 1.0, 10.0))


def test_layered_sum_and_limit():
    assert layered_curvature(1.0, 1.0, 2) == pytest.approx(0.75)
    assert layered_curvature(1.0, 1.0, 200000) == pytest.approx(6 * (np.pi ** 2 / 6 - 1.2020569031595942), rel=1e-4)
    assert misfit_strain(7e-5, 60.0, 25.0) == pytest.approx(2.45e-3)
    assert warp_deflection(8.0, 0.05) == pytest.approx(2.5e-3)
    assert holding_moment(2.0, 3.0, 0.5) == pytest.approx(3.0 * 0.125 * 2.0 / 12)


def test_fe_bilayer_and_layers():
    k = strip_fe([(1.0, 1.0), (1.0, 1.0)], 40.0, [0.0, 1e-3], ne_x=200, ne_per_layer=4)[0]
    assert k == pytest.approx(7.5e-4, rel=5e-3)
    k = strip_fe([(1.0, 1.0), (0.5, 5.0)], 30.0, [0.0, 1e-3], ne_x=240, ne_per_layer=4)[0]
    assert k == pytest.approx(bilayer_curvature(1e-3, 0.5, 1.0, 5.0, 1.0), rel=1e-2)
    k = strip_fe([(1.0, 1.0)] * 3, 60.0, [1e-3] * 3, ne_x=300, ne_per_layer=4, sequential=True)[0]
    assert k == pytest.approx(layered_curvature(1e-3, 1.0, 3), rel=5e-3)
