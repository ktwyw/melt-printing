"""How well the layers weld (Chapter 8).

Two layers in contact weld as the chains near the interface leave their tubes by reptation and cross
it. Under a constant temperature the degree of healing grows as (t/t_rep)^(1/4) until it reaches one
at the reptation time (Wool and O'Connor 1981). Under a changing temperature each interval counts in
proportion to 1/t_rep(T), so the degree of healing is the quarter power of the healing integral.

    wlf_shift            shift factor from the WLF equation, matched to a reference temperature
    reptation_time       t_rep(T) = t_rep(T_ref) a_T(T)
    healing_isothermal   (t/t_rep)^(1/4), capped at one
    healing_integral     the integral of dt/t_rep(T(t)) over a sampled history
    healing              the degree of healing along a sampled history
"""
from __future__ import annotations

import numpy as np

T_G, C1, C2 = 60.0, 17.44, 51.6           # glass transition of PLA (assumed); "universal" WLF constants


def wlf_log10(T, Tg=T_G, c1=C1, c2=C2):
    """log10 of the WLF shift factor referred to the glass transition: -c1 (T - Tg)/(c2 + T - Tg)."""
    if c2 <= 0.0:
        raise ValueError("WLF constant c2 must be positive")
    T = np.asarray(T, float)
    if np.any(c2 + T - Tg <= 0.0):
        raise ValueError("temperature must be above the Vogel temperature Tg - c2")
    return -c1 * (T - Tg) / (c2 + T - Tg)


def wlf_shift(T, T_ref=210.0, Tg=T_G, c1=C1, c2=C2):
    """Shift factor a_T referred to T_ref; infinite at and below the glass transition."""
    if c2 <= 0.0:
        raise ValueError("WLF constant c2 must be positive")
    if T_ref <= Tg:
        raise ValueError("reference temperature T_ref must be above Tg")
    T = np.asarray(T, float)
    out = np.full(T.shape, np.inf)
    ok = T > Tg
    out[ok] = 10.0 ** (wlf_log10(T[ok], Tg, c1, c2) - wlf_log10(T_ref, Tg, c1, c2))
    return out if out.ndim else float(out)


def reptation_time(T, t_ref=0.03, T_ref=210.0, shift=None):
    """Reptation time [s] at T: t_ref times the shift factor (WLF unless `shift` is given)."""
    a = wlf_shift(T, T_ref) if shift is None else shift(T)
    return t_ref * np.asarray(a, float)


def healing_isothermal(t, t_rep):
    """Degree of healing after a time t at constant temperature: min(1, (t/t_rep)^(1/4))."""
    t_arr = np.asarray(t, float)
    t_rep_arr = np.asarray(t_rep, float)
    if np.any(t_arr < 0.0):
        raise ValueError("time t must be non-negative")
    if np.any(t_rep_arr <= 0.0):
        raise ValueError("reptation time t_rep must be positive")
    return np.minimum(1.0, (t_arr / t_rep_arr) ** 0.25)


def healing_integral(t, T, t_ref=0.03, T_ref=210.0, shift=None):
    """Cumulative integral of dt/t_rep(T(t)) along a sampled history, by the trapezoidal rule."""
    t = np.asarray(t, float)
    rate = 1.0 / reptation_time(T, t_ref, T_ref, shift)
    return np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])


def healing(t, T, t_ref=0.03, T_ref=210.0, shift=None):
    """Degree of healing along a sampled history: min(1, I^(1/4)) with I the healing integral."""
    return np.minimum(1.0, healing_integral(t, T, t_ref, T_ref, shift) ** 0.25)
