"""Contact melting of the filament at the bottom of the hot end (Chapter 3).

Above the melting limit of Chapter 2 the axis of the filament is still below the melting
temperature T* when it reaches the bottom of the bore. The cold core (the part of the cross-section
below T*) is pressed against the hot bottom wall and melts there through a thin film of melt.
Heat crosses the film by conduction, so in steady state the film thickness delta follows from

    k (T_w - T*) / delta = rho U e,     e = c_p (T* - Tbar_core),

the heat flux needed to bring the arriving core, at mean temperature Tbar_core, to T*.
All the plastic outside a radius r, melted around the core or at the contact, flows inward through
the film to the orifice of radius R_e, so the film carries Q(r) = pi U (R_f^2 - r^2), and the pressure
under the core follows from slit flow of the melt in the film (lubrication approximation).

The bottom of the bore is taken as flat, with the orifice at its centre.

Slit flow: for a slit of half-gap b at pressure gradient G, tau = G y and, for any melt,
    q = 2 b^2 int_0^1 xi gd(tau_w xi) dxi,   tau_w = G b,
which for a power law is q = 2 b^2 n/(2n + 1) (tau_w/m)^(1/n), and for a Newtonian liquid
q = G (2b)^3 / (12 mu).
"""
from __future__ import annotations

import numpy as np

from .heating import Rod
from .nozzle import simpson_weights, capillary_drop
from .rheology import PowerLaw


# ---------------------------------------------------------------- slit flow
def slit_rate_function(tau_w, fluid, T=None, n_points: int = 201):
    """Psi(tau_w) = int_0^1 xi gd(tau_w xi) dxi; q = 2 b^2 Psi."""
    xi = np.linspace(0.0, 1.0, n_points)
    w = simpson_weights(n_points)
    tau_w = np.asarray(tau_w, dtype=float)
    return np.sum(w * xi * fluid.shear_rate(tau_w[..., None] * xi, T), axis=-1)


def slit_flux(G, b, fluid, T=None, n_points: int = 201):
    """Flow per unit width [m^2/s] through a slit of half-gap b at pressure gradient G."""
    return 2.0 * b ** 2 * slit_rate_function(np.asarray(G, dtype=float) * b, fluid, T, n_points)


def slit_gradient(q, b, fluid, T=None, n_points: int = 201, n_table: int = 241, n_newton: int = 4):
    """Pressure gradient [Pa/m] that drives q [m^2/s] through a slit of half-gap b, for any melt.

    Solves Psi(tau_w) = q/(2 b^2) for the wall stress: a first guess from a table of Psi on a
    logarithmic grid of tau_w (interpolated in log-log), then Newton steps on log tau_w with the
    exact quadrature, the slope d ln Psi/d ln tau_w taken by a finite difference. Psi increases with
    tau_w, so the root is unique. Zero flux gives zero gradient."""
    q_arr = np.asarray(q, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if np.any(q_arr < 0.0):
        raise ValueError("slit flux q must be non-negative")
    if np.any(b_arr <= 0.0):
        raise ValueError("slit half-gap b must be positive")
    q_b, b_b = np.broadcast_arrays(q_arr, b_arr)
    target = q_b / (2.0 * b_b ** 2)
    out = np.zeros_like(target, dtype=float)
    pos = target > 0.0
    if not np.any(pos):
        return out
    t_pos = target[pos]
    lt_lo, lt_hi = np.log(1e-3), np.log(1e10)
    t_min, t_max = float(np.min(t_pos)), float(np.max(t_pos))
    for _ in range(20):
        if float(slit_rate_function(np.exp(lt_lo), fluid, T, n_points)) <= t_min or lt_lo <= -100.0:
            break
        lt_lo -= 10.0
    for _ in range(20):
        if float(slit_rate_function(np.exp(lt_hi), fluid, T, n_points)) >= t_max or lt_hi >= 100.0:
            break
        lt_hi += 10.0
    lt = np.linspace(lt_lo, lt_hi, n_table)
    lpsi = np.log(np.maximum(slit_rate_function(np.exp(lt), fluid, T, n_points), 1e-300))
    x = np.interp(np.log(t_pos), lpsi, lt)
    log_t = np.log(t_pos)
    h = 1e-6
    for _ in range(n_newton):
        f0 = np.log(np.maximum(slit_rate_function(np.exp(x), fluid, T, n_points), 1e-300))
        f1 = np.log(np.maximum(slit_rate_function(np.exp(x + h), fluid, T, n_points), 1e-300))
        slope = np.where(f1 > f0, (f1 - f0) / h, 1.0)
        x = x - (f0 - log_t) / slope
    out[pos] = np.exp(x) / b_b[pos]
    return out


def slit_gradient_power_law(q, b, fluid: PowerLaw, T=None):
    """Closed form of `slit_gradient` for a power-law melt."""
    n = fluid.n
    T = fluid.T_ref if T is None else T
    m_T = fluid.m * fluid.shift(T) ** n
    tau_w = m_T * ((2 * n + 1) * np.asarray(q, dtype=float) / (2 * n * b ** 2)) ** n
    return tau_w / b


# ---------------------------------------------------------------- the cold core
def core_state(Q, T_w, T0=25.0, T_star=170.0, L=15e-3, alpha=5.824e-8, rod: Rod | None = None,
               n_xi: int = 4001):
    """Radius fraction xi_s of the core still below T_star at the end of the block, and its mean temperature [C].

    Returns (0, T_star) when the whole cross-section has reached T_star (below the melting limit), and
    (1, the area mean) when none of it has (possible only with an imperfect contact, Bi finite)."""
    rod = Rod() if rod is None else rod
    Fo = np.pi * alpha * L / Q
    th_star = (T_star - T0) / (T_w - T0)
    xi = np.linspace(0.0, 1.0, n_xi)
    th = rod.profile(xi, Fo)
    if th[0] >= th_star:
        return 0.0, T_star
    if th[-1] < th_star:
        y = th * xi
        return 1.0, float(T0 + (T_w - T0) * 2.0 * np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(xi)))
    j = int(np.argmax(th >= th_star))                    # first point above the criterion
    xs = xi[j - 1] + (th_star - th[j - 1]) * (xi[j] - xi[j - 1]) / (th[j] - th[j - 1])
    inside = xi < xs
    x_in = np.append(xi[inside], xs)
    t_in = np.append(th[inside], th_star)
    y_in = t_in * x_in
    mean = 2.0 * np.sum(0.5 * (y_in[1:] + y_in[:-1]) * np.diff(x_in)) / xs ** 2
    return float(xs), float(T0 + (T_w - T0) * mean)


# ---------------------------------------------------------------- the melt film and the force
def film_thickness(U, T_w, T_core, T_star=170.0, rho=1240.0, cp=1800.0, k=0.13):
    """Steady thickness [m] of the melt film under the core: k (T_w - T*)/delta = rho U cp (T* - T_core)."""
    if np.any(np.asarray(U) <= 0.0) or rho <= 0.0 or cp <= 0.0 or k <= 0.0:
        raise ValueError("U, rho, cp and k must be positive")
    if np.any(np.asarray(T_core) >= T_star) or np.any(np.asarray(T_w) <= T_star):
        raise ValueError("contact melting requires T_core < T_star < T_w")
    return k * (T_w - T_star) / (rho * U * cp * (T_star - T_core))


def film_pressure(Rs, U, delta, Rf, Re, fluid, T_film, n_r: int = 401):
    """Radii r from Re to Rs (log-spaced) and the pressure rise p(r) - p_e [Pa] in the film there.

    The film carries q(r) = U (Rf^2 - r^2)/(2 r) per unit circumference inward, and the gradient is
    that of slit flow with half-gap delta/2. The gradient is computed once on the grid and integrated
    by the cumulative trapezoidal rule in ln r (second order)."""
    u = np.linspace(np.log(Re), np.log(Rs), n_r)
    r = np.exp(u)
    r[0], r[-1] = Re, Rs
    q = U * np.maximum(Rf ** 2 - r ** 2, 0.0) / (2.0 * r)
    g = slit_gradient(q, 0.5 * delta, fluid, T_film) * r            # dp/d(ln r)
    P = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(u))])
    return r, P


def contact_force(Q, T_w, fluid, Rf=0.875e-3, D=0.4e-3, Lc=0.6e-3, T0=25.0, T_star=170.0, L=15e-3,
                  rho=1240.0, cp=1800.0, k=0.13, rod: Rod | None = None, n_r: int = 401):
    """Force [N] on the filament, and the state behind it, with contact melting at a flat-bottomed hot end.

    Below the melting limit the force is the capillary drop times the filament area. Above it the
    core of radius R_s rests on a melt film; the force is the integral of the pressure over the
    filament end: the orifice at the capillary pressure p_e, the film under the core at p(r), and the
    melt around the core at p(R_s). Melt in the capillary at the cup temperature leaving the block;
    melt in the film at (T_w + T*)/2."""
    alpha = k / (rho * cp)
    rod = Rod() if rod is None else rod
    Re = 0.5 * D
    Fo = np.pi * alpha * L / Q
    T_cup = T0 + (T_w - T0) * float(rod.mean(Fo))
    p_e = float(capillary_drop(Q, Re, Lc, fluid, T_cup))
    xs, T_core = core_state(Q, T_w, T0, T_star, L, alpha, rod)
    U = Q / (np.pi * Rf ** 2)
    state = {"p_e": p_e, "T_cup": T_cup, "xi_s": xs, "T_core": T_core, "delta": np.inf, "film": 0.0}
    if xs * Rf <= Re:
        return p_e * np.pi * Rf ** 2, state
    Rs = xs * Rf
    delta = film_thickness(U, T_w, T_core, T_star, rho, cp, k)
    T_film = 0.5 * (T_w + T_star)
    rr, P = film_pressure(Rs, U, delta, Rf, Re, fluid, T_film, n_r)
    f = P * 2.0 * np.pi * rr ** 2                                   # integrand in ln r
    film = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(np.log(rr))) + P[-1] * np.pi * (Rf ** 2 - Rs ** 2)
    state.update(delta=delta, film=film, p_core_edge=P[-1])
    return p_e * np.pi * Rf ** 2 + film, state


def film_force_newtonian(U, delta, Rf, Rs, Re, mu):
    """Closed form of the film part of the force for a Newtonian film (the check of Chapter 3).

    p(r) - p_e = A [Rf^2 ln(r/Re) - (r^2 - Re^2)/2],  A = 6 mu U/delta^3; integrated over the core
    end (Re to Rs) and the melt annulus around it (at p(Rs))."""
    A = 6.0 * mu * U / delta ** 3
    P = lambda r: A * (Rf ** 2 * np.log(r / Re) - 0.5 * (r ** 2 - Re ** 2))
    I_ln = lambda r: 0.5 * r ** 2 * np.log(r / Re) - 0.25 * r ** 2          # int r ln(r/Re) dr
    I_core = 2.0 * np.pi * A * (Rf ** 2 * (I_ln(Rs) - I_ln(Re))
                                - 0.5 * ((Rs ** 4 - Re ** 4) / 4.0 - Re ** 2 * (Rs ** 2 - Re ** 2) / 2.0))
    return I_core + P(Rs) * np.pi * (Rf ** 2 - Rs ** 2)
