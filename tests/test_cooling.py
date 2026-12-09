"""Tests of the cooling of a road (Chapter 7)."""
import math

import numpy as np
import pytest

from meltprint.cooling import (effusivity, contact_temperature, layer_profile, layer_interface, lumped_cooling,
                               time_above)
from meltprint.reference import road_conduction_fv

ALPHA = 0.13 / (1240.0 * 1800.0)


def test_contact_temperature():
    e = effusivity(0.13, 1240.0, 1800.0)
    assert contact_temperature(210.0, 60.0, e, e) == pytest.approx(135.0)
    assert contact_temperature(210.0, 60.0, e, 1e9 * e) == pytest.approx(60.0, abs=1e-6)


def test_image_solution_limits_and_symmetry():
    h = 0.2e-3
    assert float(layer_interface(1e-6, h, 210.0, 60.0, ALPHA)) == pytest.approx(135.0, abs=1e-9)
    t = 2000.0                                # long time: (T0 - Ts) h / sqrt(pi alpha t)
    assert float(layer_interface(t, h, 210.0, 60.0, ALPHA)) - 60.0 == pytest.approx(
        150.0 * h / math.sqrt(math.pi * ALPHA * t), rel=1e-3)
    y = np.array([0.05e-3, 0.15e-3])          # symmetric about the insulated top y = h
    a = layer_profile(h - (y - h), 0.3, h, 210.0, 60.0, ALPHA)
    assert np.allclose(layer_profile(y, 0.3, h, 210.0, 60.0, ALPHA), a)


def test_time_above_inverts_eq_7_4():
    h = 0.2e-3
    t = time_above(lambda x: float(layer_interface(x, h, 210.0, 60.0, ALPHA)), 100.0)
    assert float(layer_interface(t, h, 210.0, 60.0, ALPHA)) == pytest.approx(100.0, abs=1e-6)


def test_fv_whole_layer_matches_image_solution():
    h, n = 0.2e-3, 10
    d = h / n
    t, Ti, _, _ = road_conduction_fv(4 * d, h, 210.0, 60.0, n_h=n, W=4 * d, H=1.5e-3,
                                     stages=[(1e-5, 100), (1e-4, 90), (1e-3, 90), (1e-2, 50)])
    sel = t >= 0.01
    assert np.max(np.abs(Ti[sel] - layer_interface(t[sel], h, 210.0, 60.0, ALPHA))) < 0.05


def test_fv_free_road_matches_lumped_at_small_biot():
    w, h = 0.443e-3, 0.2e-3
    t, _, Tm, _ = road_conduction_fv(w, h, 210.0, 60.0, Ta=25.0, h_c=20.0, n_h=10, substrate=False,
                                     stages=[(1e-3, 100), (1e-2, 100)])
    Tl = lumped_cooling(t, 210.0, 25.0, 20.0, w * h, 2 * (w + h), 1240.0, 1800.0)
    assert np.max(np.abs(Tm - Tl)) < 0.5
