"""The road and the melt under the nozzle face (Chapter 5).

Below the orifice the melt is laid down as a road of height h, the gap between the nozzle face and
the layer below. Its cross-section follows from the volume balance Q = v A; here it is taken as a
rectangle with two semicircular sides (an obround). To spread from the orifice to the road, the melt
flows outwards in the thin gap under the flat face of the nozzle, a squeeze flow that needs a
pressure at the orifice and pushes the face up.

    road_area, road_width, road_regime   the cross-section of the road
    radial_pressure                      pressure in a thin gap carrying a given radial flow q(r)
    squeeze_pressure                     pressure under the face for melt spreading from the orifice
    back_pressure, face_force            pressure at the orifice; force on the face
    squeeze_newtonian, stefan_force, stefan_force_power_law   closed forms used in the checks
"""
from __future__ import annotations

import numpy as np

from .contact import slit_gradient


def road_area(Q, v):
    """Cross-section of the road [m2]: the volume flow divided by the travel speed."""
    return Q / v


def road_width(A, h):
    """Width [m] of an obround road of area A and height h: A/h + h(1 - pi/4)."""
    if np.any(np.asarray(A) < 0.0) or np.any(np.asarray(h) <= 0.0):
        raise ValueError("road area A must be non-negative and height h must be positive")
    return A / h + h * (1.0 - np.pi / 4.0)


def road_regime(A, h, D_face):
    """Which shape the road takes.

    "round"   A < pi h^2/4: the strand is too thin to fill the gap and is not pressed;
    "pressed" the obround road is pressed by the face;
    "leaks"   the road is wider than pi D_face/2: a radial source this strong pushes melt out ahead
              of the face (Section 5.2)."""
    if A < np.pi * h ** 2 / 4.0:
        return "round"
    return "leaks" if road_width(A, h) > np.pi * D_face / 2.0 else "pressed"


def radial_pressure(r, q, h, fluid, T=None):
    """Pressure [Pa] in a gap of thickness h carrying the outward flow q(r) per unit circumference.

    The flow is locally that of a slit (Chapter 3); the pressure is zero at the outer radius r[-1]
    and is found by the trapezoidal rule in ln r on the given grid."""
    r = np.asarray(r, float)
    q = np.asarray(q, float)
    G = np.zeros_like(r)
    pos = q > 0
    G[pos] = slit_gradient(q[pos], 0.5 * h, fluid, T)
    f = G * r                                  # dp/d(ln r)
    seg = 0.5 * (f[1:] + f[:-1]) * np.diff(np.log(r))
    return np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])


def squeeze_pressure(Q, h, R_e, R_t, fluid, T=None, n_r=401):
    """Radius and pressure under the face when the flow Q spreads radially from the orifice
    (radius R_e) to the edge of the face (radius R_t), where the pressure is zero."""
    r = np.geomspace(R_e, R_t, n_r)
    return r, radial_pressure(r, Q / (2 * np.pi * r), h, fluid, T)


def back_pressure(Q, h, R_e=0.2e-3, R_t=0.5e-3, fluid=None, T=None, n_r=401):
    """Pressure [Pa] at the edge of the orifice needed to spread the melt under the face."""
    if fluid is None:
        raise ValueError("fluid must be provided")
    return float(squeeze_pressure(Q, h, R_e, R_t, fluid, T, n_r)[1][0])


def face_force(r, p, R_e):
    """Upward force [N] of the melt on the face (the annulus r) and on the orifice (pressure p[0])."""
    f = p * 2 * np.pi * r ** 2
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(np.log(r))) + p[0] * np.pi * R_e ** 2)


def squeeze_newtonian(Q, h, R_e, R_t, mu):
    """Closed form of the pressure at the orifice for a Newtonian melt: 6 mu Q ln(R_t/R_e)/(pi h^3)."""
    return 6 * mu * Q * np.log(R_t / R_e) / (np.pi * h ** 3)


def stefan_force(R, h, hdot, mu):
    """Stefan (1874): force to close the gap h between two discs of radius R at the speed hdot."""
    return 3 * np.pi * mu * R ** 4 * hdot / (2 * h ** 3)


def stefan_force_power_law(R, h, hdot, m, n):
    """Stefan's squeeze film for a power-law liquid: pi C R^(n+3)/(n+3), with the gradient
    G = C r^n = (2m/h) [(2n+1) hdot r / (n h^2)]^n from the slit law with q = hdot r/2."""
    C = (2 * m / h) * ((2 * n + 1) * hdot / (n * h ** 2)) ** n
    return np.pi * C * R ** (n + 3) / (n + 3)
