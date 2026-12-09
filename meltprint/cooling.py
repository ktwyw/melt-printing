"""How fast a road cools (Chapter 7).

    effusivity, contact_temperature   the temperature at which two bodies meet
    layer_interface                   exact interface temperature of a layer laid on a layer of the same
                                      material, with an insulated top (method of images)
    layer_profile                     the temperature through the two layers
    lumped_cooling                    mean temperature of a road that loses heat only to the air
    time_above                        how long a decreasing temperature history stays above a value
"""
from __future__ import annotations

import math

import numpy as np

_erf = np.vectorize(math.erf, otypes=[float])


def effusivity(k, rho, cp):
    """Thermal effusivity sqrt(k rho cp) [J/(m2 K s^1/2)]."""
    return math.sqrt(k * rho * cp)


def contact_temperature(T1, T2, e1, e2):
    """Temperature of the contact between two half-spaces at T1 and T2 with effusivities e1 and e2."""
    return (e1 * T1 + e2 * T2) / (e1 + e2)


def layer_profile(y, t, h, T0, Ts, alpha):
    """Temperature at height y (0 at the interface, h at the top) of a layer of thickness h laid at T0
    on a half-space at Ts of the same material, with an insulated top.

    Reflecting the half-space y < h about the insulated top gives an infinite medium with a slab
    0 < y < 2h at T0, whose solution is the sum of two error functions."""
    s = 2.0 * np.sqrt(alpha * np.asarray(t, float))
    y = np.asarray(y, float)
    return Ts + 0.5 * (T0 - Ts) * (_erf((2 * h - y) / s) + _erf(y / s))


def layer_interface(t, h, T0, Ts, alpha):
    """Interface temperature of that layer pair: Ts + (T0 - Ts)/2 erf(h/sqrt(alpha t))."""
    return Ts + 0.5 * (T0 - Ts) * _erf(h / np.sqrt(alpha * np.asarray(t, float)))


def lumped_cooling(t, T0, Ta, h_c, area, perimeter, rho, cp):
    """Mean temperature of a road of cross-section `area` that loses heat to air at Ta through its
    perimeter with the coefficient h_c, uniform over the section (small Biot number)."""
    tau = rho * cp * area / (h_c * perimeter)
    return Ta + (T0 - Ta) * np.exp(-np.asarray(t, float) / tau)


def time_above(f, T_star, t_lo=1e-8, t_hi=1e6, rtol=1e-10):
    """Time at which the decreasing history f(t) falls to T_star, by bisection on ln t.

    Returns 0 if f(t_lo) is already below T_star and inf if f(t_hi) is still above it."""
    a, b = math.log(t_lo), math.log(t_hi)
    if f(math.exp(a)) <= T_star:
        return 0.0
    if f(math.exp(b)) > T_star:
        return math.inf
    while b - a > rtol:
        m = 0.5 * (a + b)
        if f(math.exp(m)) > T_star:
            a = m
        else:
            b = m
    return math.exp(0.5 * (a + b))
