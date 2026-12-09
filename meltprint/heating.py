"""Heating of a solid filament as it moves through the hot end (Chapter 2).

Before it melts, the filament moves as a rigid rod at speed U, so every slice spends the time
t = z/U in the heated block. With axial conduction neglected, the temperature obeys the
equation of a cylinder suddenly heated at its surface,

    dT/dt = (alpha/r) d/dr (r dT/dr),

with T = T0 initially and, at the wall r = R, either a fixed temperature (Bi = inf) or heat
transfer through a contact conductance h,  -k dT/dr = h (T - T_w),  Bi = h R/k.
With theta = (T - T0)/(T_w - T0) and Fo = alpha t/R^2 = alpha z/(U R^2), separation of variables gives

    theta(xi, Fo) = 1 - sum_k C_k J0(lam_k xi) exp(-lam_k^2 Fo),
    C_k = 2 Bi / [(lam_k^2 + Bi^2) J0(lam_k)],   lam_k J1(lam_k) = Bi J0(lam_k),

which for Bi -> inf becomes C_k = 2/(lam_k J1(lam_k)) with J0(lam_k) = 0.

Only NumPy is needed: the Bessel functions are computed from their integral representation
J_n(x) = (1/pi) int_0^pi cos(n s - x sin s) ds, for which the trapezoidal rule converges
spectrally because the integrand is smooth and periodic.
"""
from __future__ import annotations

import numpy as np


def bessel_j(n: int, x, m: int | None = None):
    """Bessel function J_n(x), n = 0 or 1, by the trapezoidal rule on its integral representation."""
    x = np.asarray(x, dtype=float)
    if m is None:
        m = int(np.max(np.abs(x), initial=0.0)) + 64
    s = (np.arange(m) + 0.5) * np.pi / m           # midpoints of m panels on [0, pi]
    flat = x.ravel()
    out = np.empty(flat.shape)
    chunk = max(1, 2_000_000 // m)                 # bound the temporary array to about 16 MB
    for i in range(0, flat.size, chunk):
        out[i:i + chunk] = np.mean(np.cos(n * s - flat[i:i + chunk, None] * np.sin(s)), axis=-1)
    return out.reshape(x.shape)


def _bisect(f, a, b, n_iter=80):
    fa = f(a)
    for _ in range(n_iter):
        c = 0.5 * (a + b)
        fc = f(c)
        left = np.sign(fc) == np.sign(fa)
        a = np.where(left, c, a)
        fa = np.where(left, fc, fa)
        b = np.where(left, b, c)
    return 0.5 * (a + b)


def bessel_zeros(n: int, k: int):
    """First k positive zeros of J_n (n = 0 or 1), bracketed around McMahon's estimate and bisected."""
    j = np.arange(1, k + 1)
    beta = (j + 0.5 * n - 0.25) * np.pi          # McMahon: j_{n,k} ~ beta - (4n^2 - 1)/(8 beta)
    guess = beta - (4 * n * n - 1) / (8 * beta)
    return _bisect(lambda x: bessel_j(n, x), guess - 0.4, guess + 0.4)


def rod_eigenvalues(Bi=np.inf, k: int = 100):
    """First k roots of lam J1(lam) = Bi J0(lam); the zeros of J0 when Bi is infinite.

    The k-th root lies between the (k-1)-th zero of J1 (0 for k = 1) and the k-th zero of J0."""
    if not (Bi > 0.0):
        raise ValueError("Biot number Bi must be positive")
    if k < 1:
        raise ValueError("k must be at least 1")
    j0 = bessel_zeros(0, k)
    if not np.isfinite(Bi):
        return j0
    j1 = np.concatenate([[0.0], bessel_zeros(1, k - 1)])
    f = lambda x: x * bessel_j(1, x) - Bi * bessel_j(0, x)
    return _bisect(f, j1 + 1e-12, j0 - 1e-12)


class Rod:
    """Temperature of a filament heated through its surface (series solution)."""

    def __init__(self, Bi=np.inf, k: int = 100):
        self.Bi = Bi
        self.lam = rod_eigenvalues(Bi, k)
        lam = self.lam
        if np.isfinite(Bi):
            self.C = 2 * Bi / ((lam ** 2 + Bi ** 2) * bessel_j(0, lam))
            self.M = 4 * Bi ** 2 / (lam ** 2 * (lam ** 2 + Bi ** 2))
        else:
            self.C = 2 / (lam * bessel_j(1, lam))
            self.M = 4 / lam ** 2

    def centre(self, Fo):
        """Dimensionless temperature on the axis, theta(0, Fo)."""
        Fo = np.asarray(Fo, dtype=float)
        return 1 - np.sum(self.C * np.exp(-np.multiply.outer(Fo, self.lam ** 2)), axis=-1)

    def mean(self, Fo):
        """Area-mean (cup) temperature: for a rigid rod every point moves at the same speed."""
        Fo = np.asarray(Fo, dtype=float)
        return 1 - np.sum(self.M * np.exp(-np.multiply.outer(Fo, self.lam ** 2)), axis=-1)

    def profile(self, xi, Fo):
        """theta(xi, Fo) at radial positions xi = r/R for one Fourier number."""
        xi = np.asarray(xi, dtype=float)
        J = bessel_j(0, np.multiply.outer(xi, self.lam))
        return 1 - J @ (self.C * np.exp(-self.lam ** 2 * Fo))

    def fourier_for_centre(self, theta):
        """Fourier number at which the axis reaches theta (bisection; theta_c increases with Fo)."""
        if not 0.0 < theta < 1.0:
            raise ValueError("theta must lie between 0 and 1")
        # at Fo = 1e-4 the series has converged (exp(-lam_100^2 Fo) ~ 5e-5) and the axis is still cold
        a, b = 1e-4, 1.0
        if self.centre(a) >= theta:
            raise ValueError("theta is too small for the series: the axis reaches it before Fo = 1e-4")
        while self.centre(b) < theta:
            b *= 2
        return float(_bisect(lambda F: self.centre(F) - theta, np.array(a), np.array(b), n_iter=100))

    def fourier_for_mean(self, theta):
        """Fourier number at which the area-mean temperature reaches theta (bisection)."""
        if not 0.0 < theta < 1.0:
            raise ValueError("theta must lie between 0 and 1")
        a, b = 1e-8, 1.0
        if self.mean(a) >= theta:
            raise ValueError("theta is too small for the series: the mean reaches it before Fo = 1e-8")
        while self.mean(b) < theta:
            b *= 2
        return float(_bisect(lambda F: self.mean(F) - theta, np.array(a), np.array(b), n_iter=100))


def melting_limit(T_w, T0=25.0, T_star=170.0, L=15e-3, alpha=5.824e-8, Bi=np.inf, rod: Rod | None = None,
                  criterion: str = "axis"):
    """Largest volume flow [m^3/s] for which the filament reaches T_star at the end of the block:
    on its axis (criterion="axis", Chapter 2) or, as an alternative criterion, on the area mean
    (criterion="mean").

    Q = pi R^2 U and Fo = alpha L/(U R^2) give Q = pi alpha L / Fo*, independent of the
    filament radius except through Bi."""
    if criterion not in ("axis", "mean"):
        raise ValueError('criterion must be "axis" or "mean"')
    if not T0 < T_star < T_w:
        raise ValueError("the melting temperature must lie between the entry and block temperatures")
    rod = Rod(Bi) if rod is None else rod
    theta = (T_star - T0) / (T_w - T0)
    Fo_star = rod.fourier_for_centre(theta) if criterion == "axis" else rod.fourier_for_mean(theta)
    return np.pi * alpha * L / Fo_star


def cup_temperature(Q, T_w, T0=25.0, L=15e-3, alpha=5.824e-8, Bi=np.inf, rod: Rod | None = None):
    """Area-mean temperature [C] of the filament leaving a block of length L at flow rate Q."""
    rod = Rod(Bi) if rod is None else rod
    return T0 + (T_w - T0) * rod.mean(np.pi * alpha * L / np.asarray(Q, dtype=float))
