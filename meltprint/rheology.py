"""Shear-thinning melt models (generalized Newtonian fluids): power law and Carreau–Yasuda with an
Arrhenius temperature shift, and the Cross-WLF model.

Every model offers the same two functions, which the rest of the package uses:

    viscosity(gd, T)   shear viscosity [Pa s] at shear rate gd [1/s] and temperature T [C]
    shear_rate(tau, T) shear rate at shear-stress magnitude tau [Pa]: the inverse flow curve

Temperatures are in degrees Celsius. In `PowerLaw` and `CarreauYasuda` temperature enters through the shift factor

    a_T = exp[E_R (1/(T + 273.15) - 1/(T_ref + 273.15))],

with E_R = E_a/R the activation temperature in kelvin. The viscosity at temperature T and
shear rate gd is a_T times the viscosity at T_ref and shear rate a_T gd (time-temperature
superposition), so the whole flow curve shifts along a line of slope -1 in log-log.

`CrossWLF` (Chapter 10) is the Cross model with a WLF zero-shear viscosity, the form in which measured
viscosities of printing filaments are often published.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

KELVIN = 273.15


def _check_positive(name, value):
    if not np.all(np.asarray(value) > 0):
        raise ValueError(f"{name} must be positive")


def arrhenius_shift(T, T_ref, E_R):
    """Shift factor a_T = exp[E_R (1/T_K - 1/T_ref,K)] for temperatures in degrees Celsius."""
    return np.exp(E_R * (1.0 / (np.asarray(T, dtype=float) + KELVIN) - 1.0 / (T_ref + KELVIN)))


@dataclass(frozen=True)
class PowerLaw:
    """eta = m a_T (a_T gd)^(n - 1)  (Ostwald-de Waele with time-temperature superposition)."""
    m: float                 # consistency at T_ref [Pa s^n]
    n: float                 # power-law index, 0 < n <= 1
    T_ref: float = 210.0     # reference temperature [C]
    E_R: float = 0.0         # activation temperature [K]

    def __post_init__(self):
        _check_positive("m", self.m)
        if not 0.0 < self.n <= 1.0:
            raise ValueError("the power-law index must lie in (0, 1]")

    def shift(self, T):
        """Temperature shift factor a_T."""
        return arrhenius_shift(T, self.T_ref, self.E_R)

    def viscosity(self, gd, T=None):
        """Shear viscosity [Pa s] at shear rate gd [1/s] and temperature T [C]."""
        T = self.T_ref if T is None else T
        gd = np.asarray(gd, dtype=float)
        _check_positive("shear rate", gd)
        aT = self.shift(T)
        return self.m * aT ** self.n * gd ** (self.n - 1.0)

    def shear_rate(self, tau, T=None):
        """Shear rate at shear stress tau, in closed form."""
        T = self.T_ref if T is None else T
        tau = np.maximum(np.asarray(tau, dtype=float), 0.0)
        return (tau / (self.m * self.shift(T) ** self.n)) ** (1.0 / self.n)


@dataclass(frozen=True)
class CarreauYasuda:
    """eta = a_T eta0 [1 + (a_T lam gd)^a]^((n - 1)/a)."""
    eta0: float              # zero-shear viscosity at T_ref [Pa s]
    lam: float               # time constant at T_ref [s]
    n: float                 # power-law index of the shear-thinning branch
    a: float                 # Yasuda transition parameter
    T_ref: float = 210.0     # reference temperature [C]
    E_R: float = 0.0         # activation temperature [K]

    def __post_init__(self):
        for name in ("eta0", "lam", "a"):
            _check_positive(name, getattr(self, name))
        if not 0.0 < self.n <= 1.0:
            raise ValueError("the power-law index must lie in (0, 1]")

    def shift(self, T):
        """Temperature shift factor a_T."""
        return arrhenius_shift(T, self.T_ref, self.E_R)

    def viscosity(self, gd, T=None):
        """Shear viscosity [Pa s] at shear rate gd [1/s] and temperature T [C]."""
        T = self.T_ref if T is None else T
        aT = self.shift(T)
        x = aT * self.lam * np.maximum(np.asarray(gd, dtype=float), 0.0)
        return aT * self.eta0 * (1.0 + x ** self.a) ** ((self.n - 1.0) / self.a)

    def power_law_at(self, gd, T=None):
        """Local power-law approximation (the tangent in log-log) at shear rate gd and temperature T."""
        T = self.T_ref if T is None else float(T)
        gd = float(gd)
        h = 1e-4
        e1 = float(self.viscosity(gd * np.exp(-h), T))
        e2 = float(self.viscosity(gd * np.exp(h), T))
        n_loc = 1.0 + (np.log(e2) - np.log(e1)) / (2 * h)
        m_loc = float(self.viscosity(gd, T)) * gd ** (1.0 - n_loc)
        return PowerLaw(m=m_loc, n=n_loc, T_ref=T, E_R=0.0)

    def shear_rate(self, tau, T=None, tol: float = 1e-12, max_iter: int = 100):
        """Inverse flow curve by Newton's method on log(gd); written out so it can be read.

        The stress tau = eta(gd) gd increases monotonically with gd, so the root is unique."""
        T = self.T_ref if T is None else T
        tau = np.maximum(np.asarray(tau, dtype=float), 0.0)
        T = np.broadcast_to(np.asarray(T, dtype=float), tau.shape)
        out = np.zeros_like(tau)
        pos = tau > 0
        if not np.any(pos):
            return out
        t, Tp = tau[pos], T[pos]
        aT = self.shift(Tp)
        # start from the smaller of the Newtonian and power-law estimates
        g_newt = t / (aT * self.eta0)
        m_pl = aT * self.eta0 * (aT * self.lam) ** (self.n - 1.0)
        g_pl = (t / m_pl) ** (1.0 / self.n)
        lg = np.log(np.minimum(g_newt, g_pl))
        h = 1e-7
        for _ in range(max_iter):
            g = np.exp(lg)
            f = np.log(self.viscosity(g, Tp) * g) - np.log(t)
            slope = (np.log(self.viscosity(g * np.exp(h), Tp)) - np.log(self.viscosity(g, Tp))) / h + 1.0
            step = f / np.maximum(slope, 1e-6)
            lg = lg - np.clip(step, -5.0, 5.0)
            if np.max(np.abs(f)) < tol:
                break
        out[pos] = np.exp(lg)
        return out


@dataclass(frozen=True)
class CrossWLF:
    """eta = eta0(T)/[1 + (eta0 gd/tau_star)^(1 - n)],  eta0 = D1 exp[-A1 (T - T_star)/(A2 + T - T_star)].

    The Cross-WLF model (Chapter 10). T_star is the reference temperature of the WLF term, often the glass
    transition, in degrees Celsius; tau_star is the stress at which shear thinning sets in."""
    D1: float                # zero-shear viscosity at T_star [Pa s]
    A1: float                # WLF constant (dimensionless)
    A2: float                # WLF constant [K]
    T_star: float            # WLF reference temperature [C]
    tau_star: float          # stress at the onset of shear thinning [Pa]
    n: float                 # power-law index of the thinning branch

    def __post_init__(self):
        for name in ("D1", "A2", "tau_star"):
            _check_positive(name, getattr(self, name))
        if not 0.0 < self.n <= 1.0:
            raise ValueError("the power-law index must lie in (0, 1]")

    def eta0(self, T):
        """Zero-shear viscosity [Pa s] at temperature T [C]."""
        dT = np.asarray(T, dtype=float) - self.T_star
        return self.D1 * np.exp(-self.A1 * dT / (self.A2 + dT))

    def viscosity(self, gd, T=None):
        """Shear viscosity [Pa s] at shear rate gd [1/s] and temperature T [C] (T_star if not given)."""
        T = self.T_star if T is None else T
        e0 = self.eta0(T)
        return e0 / (1.0 + (e0 * np.maximum(np.asarray(gd, dtype=float), 0.0) / self.tau_star) ** (1.0 - self.n))

    def shear_rate(self, tau, T=None, tol: float = 1e-11, max_iter: int = 60):
        """Inverse flow curve by Newton's method on x = ln gd.

        With y = (eta0 gd/tau_star)^(1-n) the stress is tau = eta0 gd/(1 + y), so
        f(x) = ln(eta0) + x - ln(1 + y) - ln(tau) and f'(x) = 1 - (1 - n) y/(1 + y) > 0: the root is unique."""
        T = self.T_star if T is None else T
        tau = np.maximum(np.asarray(tau, dtype=float), 0.0)
        T = np.broadcast_to(np.asarray(T, dtype=float), tau.shape)
        out = np.zeros_like(tau)
        pos = tau > 0
        if not np.any(pos):
            return out
        t, e0 = tau[pos], self.eta0(T[pos])
        # start from the smaller of the Newtonian and power-law estimates
        g_pl = (t / (e0 * (e0 / self.tau_star) ** (self.n - 1.0))) ** (1.0 / self.n)
        x = np.log(np.minimum(t / e0, g_pl))
        for _ in range(max_iter):
            y = (e0 * np.exp(x) / self.tau_star) ** (1.0 - self.n)
            step = (np.log(e0) + x - np.log1p(y) - np.log(t)) / (1.0 - (1.0 - self.n) * y / (1.0 + y))
            x = x - step
            if np.max(np.abs(step)) < tol:
                break
        out[pos] = np.exp(x)
        return out
