"""Swell and drawing of the strand between the orifice and the layer (Chapter 6).

    tanner_swell          swell ratio of an elastic melt leaving a tube (Tanner 1970)
    recoverable_shear     N1/(2 tau_w) estimated as tau_w/G with the modulus G = eta0/lambda
    swell_ratio           the two together, for any flow through the orifice
    draw_strand           drawing of a free strand under constant tension: thin-filament equations for
                          any melt in uniaxial extension, with lumped cooling in air; RK4 and shooting
    draw_newtonian, draw_power_law   closed forms for an isothermal strand (Matovich and Pearson 1969)
"""
from __future__ import annotations

import numpy as np

from .nozzle import wall_stress

SQ3 = np.sqrt(3.0)


def tanner_swell(S_R):
    """Swell ratio d/D = 0.1 + (1 + S_R^2/2)^(1/6), with S_R = N1/(2 tau_w) at the wall."""
    return 0.1 + (1.0 + 0.5 * np.asarray(S_R, float) ** 2) ** (1.0 / 6.0)


def recoverable_shear(tau_w, eta0, lam):
    """S_R = tau_w/G with the modulus G = eta0/lam. With time-temperature superposition the
    zero-shear viscosity and the time lam shift by the same factor, so G does not depend on T."""
    return np.asarray(tau_w, float) * lam / eta0


def swell_ratio(Q, R_e, melt, T=None):
    """Swell ratio of the strand leaving a tube of radius R_e at flow Q (Tanner, with S_R = tau_w/G)."""
    if not (hasattr(melt, "eta0") and hasattr(melt, "lam")):
        raise TypeError("swell_ratio requires a melt model with 'eta0' and 'lam' attributes")
    tau_w = wall_stress(Q, R_e, melt, T)
    return tanner_swell(recoverable_shear(tau_w, melt.eta0, melt.lam)), tau_w


def _ext_rate(sigma, melt, T):
    """Extension rate at the tensile stress sigma: sigma = 3 eta(sqrt3 e) e = sqrt3 tau(sqrt3 e)."""
    return melt.shear_rate(sigma / SQ3, T) / SQ3


def _rhs(u, T, F, Q, melt, h_c, T_a, rho, cp):
    du = _ext_rate(F * u / Q, melt, T)
    r = np.sqrt(Q / (np.pi * u))
    dT = -h_c * 2.0 * np.pi * r * (T - T_a) / (rho * cp * Q) if h_c > 0 else 0.0 * T
    return du, dT


def integrate_strand(F, Q, u0, T0, L, melt, h_c=0.0, T_a=25.0, rho=1240.0, cp=1800.0, n_steps=400):
    """Speed and temperature along a strand under the tension F, by the classical Runge-Kutta method.

    Mass: A u = Q. Momentum without inertia, gravity and surface tension: F = A sigma is constant.
    Energy, lumped over the cross-section: rho cp Q dT/dz = -h_c 2 pi r (T - T_a)."""
    z = np.linspace(0.0, L, n_steps + 1)
    dz = L / n_steps
    u = np.empty_like(z); T = np.empty_like(z)
    u[0], T[0] = u0, T0
    with np.errstate(all="ignore"):              # a trial tension far too large overflows; it is caught below
        _steps(u, T, dz, n_steps, F, Q, u0, melt, h_c, T_a, rho, cp)
    return z, u, T


def _steps(u, T, dz, n_steps, F, Q, u0, melt, h_c, T_a, rho, cp):
    for i in range(n_steps):
        k1 = _rhs(u[i], T[i], F, Q, melt, h_c, T_a, rho, cp)
        k2 = _rhs(u[i] + 0.5 * dz * k1[0], T[i] + 0.5 * dz * k1[1], F, Q, melt, h_c, T_a, rho, cp)
        k3 = _rhs(u[i] + 0.5 * dz * k2[0], T[i] + 0.5 * dz * k2[1], F, Q, melt, h_c, T_a, rho, cp)
        k4 = _rhs(u[i] + dz * k3[0], T[i] + dz * k3[1], F, Q, melt, h_c, T_a, rho, cp)
        u[i + 1] = u[i] + dz / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        T[i + 1] = T[i] + dz / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        if not np.isfinite(u[i + 1]) or u[i + 1] > 1e6 * u0:
            u[i + 1:] = np.inf
            T[i + 1:] = T[i]
            break


def draw_strand(Q, u0, D, L, melt, T0, h_c=0.0, T_a=25.0, rho=1240.0, cp=1800.0, n_steps=400, rtol=1e-10):
    """Tension [N] that draws a strand from the speed u0 to D u0 over the length L, with the profiles.

    The final speed rises with the tension, so the tension is the single root of ln(u(L)/(D u0)) in
    ln F, found by bisection to bracket it and then the Illinois method.
    Returns F, z, u, T."""
    if Q <= 0.0 or u0 <= 0.0 or L <= 0.0:
        raise ValueError("Q, u0 and L must be positive")
    if D < 1.0:
        raise ValueError("draw ratio D must be at least 1")
    if D == 1.0:
        z, u, T = integrate_strand(0.0, Q, u0, T0, L, melt, h_c, T_a, rho, cp, n_steps)
        return 0.0, z, u, T
    target = np.log(D)

    def g(lnF):
        u = integrate_strand(np.exp(lnF), Q, u0, T0, L, melt, h_c, T_a, rho, cp, n_steps)[1][-1]
        return np.log(u / u0) - target if np.isfinite(u) else 50.0

    eta = float(melt.viscosity(1e-6, T0))
    if not (np.isfinite(eta) and eta > 0.0):
        raise ValueError("melt viscosity at T0 must be finite and positive")
    a = np.log(3 * eta * Q * target / L) - 20.0
    b = a + 40.0
    ga, gb = g(a), g(b)
    for _ in range(10):
        if ga <= 0.0:
            break
        b, gb = a, ga
        a -= 20.0
        ga = g(a)
    for _ in range(10):
        if gb >= 0.0:
            break
        a, ga = b, gb
        b += 20.0
        gb = g(b)
    if ga > 0.0 or gb < 0.0:
        raise RuntimeError("could not bracket a finite drawing tension for the requested draw ratio D")
    for _ in range(40):                                # bisection until the bracket is modest
        if b - a < 1.0:
            break
        m = 0.5 * (a + b); gm = g(m)
        if gm > 0:
            b, gb = m, gm
        else:
            a, ga = m, gm
    side, c = 0, 0.5 * (a + b)
    for _ in range(100):                               # Illinois
        if gb == ga:
            break
        c = (a * gb - b * ga) / (gb - ga)
        gc = g(c)
        if gc > 0:
            b, gb = c, gc
            if side == -1:
                ga *= 0.5
            side = -1
        else:
            a, ga = c, gc
            if side == 1:
                gb *= 0.5
            side = 1
        if abs(gc) < rtol:
            break
    F = float(np.exp(c))
    z, u, T = integrate_strand(F, Q, u0, T0, L, melt, h_c, T_a, rho, cp, n_steps)
    return F, z, u, T


def draw_newtonian(Q, u0, D, L, mu, z=None):
    """Isothermal Newtonian strand (Matovich and Pearson 1969): F = 3 mu Q ln D / L and
    u = u0 D^(z/L)."""
    if Q <= 0.0 or u0 <= 0.0 or L <= 0.0 or mu <= 0.0:
        raise ValueError("Q, u0, L and mu must be positive")
    if D < 1.0:
        raise ValueError("draw ratio D must be at least 1")
    F = 3.0 * mu * Q * np.log(D) / L
    return (F, None) if z is None else (F, u0 * D ** (np.asarray(z) / L))


def draw_power_law(Q, u0, D, L, m, n, z=None):
    """Isothermal power-law strand: sigma = 3^((n+1)/2) m e^n gives u^s = u0^s + s K z with
    s = 1 - 1/n and K = (F/(3^((n+1)/2) m Q))^(1/n)."""
    if Q <= 0.0 or u0 <= 0.0 or L <= 0.0 or m <= 0.0:
        raise ValueError("Q, u0, L and m must be positive")
    if D < 1.0:
        raise ValueError("draw ratio D must be at least 1")
    if not 0.0 < n <= 1.0:
        raise ValueError("the power-law index must lie in (0, 1]")
    if abs(1.0 - n) < 1e-12:
        return draw_newtonian(Q, u0, D, L, m, z=z)
    if D == 1.0:
        return (0.0, None) if z is None else (0.0, np.full_like(np.asarray(z, dtype=float), u0, dtype=float))
    s = 1.0 - 1.0 / n
    ex = np.expm1(s * np.log(D))
    K = u0 ** s * ex / (s * L)
    F = 3.0 ** ((n + 1) / 2) * m * Q * K ** n
    if z is None:
        return F, None
    u = u0 * np.exp(np.log1p((np.asarray(z, dtype=float) / L) * ex) / s)
    return F, u
