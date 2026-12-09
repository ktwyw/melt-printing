"""Why printed parts warp (Chapter 9).

A new layer freezes, at the glass transition, onto a part that is already colder. As it cools further
it wants to shrink by alpha (T_g - T_b), where T_b is the temperature of the part below, but it is
bonded to that part, so the pair bends like a bimetallic strip (Timoshenko 1925).

    misfit_strain          alpha (T_g - T_b)
    bilayer_curvature      Timoshenko's curvature of two bonded layers with a misfit strain
    layered_curvature      curvature of a free strip built layer by layer, by superposing bilayers
    warp_deflection        rise of the ends of a strip of length L with curvature kappa
    holding_moment         bending moment per unit width that keeps the strip flat
"""
from __future__ import annotations

import numpy as np


def misfit_strain(alpha, T_g, T_b):
    """Strain by which a layer frozen at T_g would shrink relative to a part below at T_b."""
    return alpha * (T_g - T_b)


def bilayer_curvature(eps, h1, h2, E1=1.0, E2=1.0):
    """Timoshenko (1925): curvature of a bonded bilayer whose layer 1 (thickness h1, modulus E1)
    has the misfit strain eps relative to layer 2 (h2, E2); positive when layer 1 is on the
    concave side, as when it shrinks."""
    if np.any(np.asarray(h1) <= 0.0) or np.any(np.asarray(h2) <= 0.0):
        raise ValueError("layer thicknesses h1 and h2 must be positive")
    if np.any(np.asarray(E1) <= 0.0) or np.any(np.asarray(E2) <= 0.0):
        raise ValueError("moduli E1 and E2 must be positive")
    m, n = h1 / h2, E1 / E2
    H = h1 + h2
    return 6 * eps * (1 + m) ** 2 / (H * (3 * (1 + m) ** 2 + (1 + m * n) * (m ** 2 + 1 / (m * n))))


def layered_curvature(eps, h, N):
    """Curvature of a free strip of N equal layers, each frozen with the misfit eps onto the layers
    below: the sum of the curvatures of bilayers of one layer on k - 1 layers,
    (6 eps/h) sum_{k=2}^{N} (k - 1)/k^3, valid by superposition in linear elasticity."""
    if np.any(np.asarray(h) <= 0.0):
        raise ValueError("layer thickness h must be positive")
    if int(N) < 1:
        raise ValueError("number of layers N must be at least 1")
    k = np.arange(2, int(N) + 1, dtype=float)
    return 6 * eps / h * np.sum((k - 1) / k ** 3)


def warp_deflection(kappa, L):
    """Rise of the ends of a strip of length L bent to the curvature kappa, measured from its middle:
    kappa L^2/8 for small curvature."""
    return kappa * L ** 2 / 8


def holding_moment(kappa, E, H):
    """Bending moment per unit width [N m/m] that holds a strip of thickness H flat against a free
    curvature kappa: E H^3 kappa/12."""
    return E * H ** 3 * kappa / 12
