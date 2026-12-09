"""Pressure-driven flow of a melt through the nozzle of a printer: a cone and a capillary.

Capillary (a tube of radius R and length L).  The shear stress grows linearly from the axis,
tau = tau_w xi with xi = r/R and tau_w = G R/2, and integrating the velocity by parts gives,
for ANY flow curve gd(tau) (Rabinowitsch 1929),

    Q / (pi R^3) = Phi(tau_w) = int_0^1 xi^2 gd(tau_w xi) dxi .

For a power-law melt, tau_w = m a_T^n [(3n + 1)/n  Q/(pi R^3)]^n in closed form.

Cone (half-angle beta, from the bore radius R0 down to the capillary radius Re).  In the
lubrication approximation the flow at each cross-section is that of a tube of the local
radius r, so dp/dz = 2 tau_w(r)/r with dz = -dr/tan(beta):

    dp_cone = (2/tan beta) int_{Re}^{R0} tau_w(r) d(ln r) .

For a power-law melt this integral has the closed form of `cone_drop_power_law`.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .rheology import PowerLaw


def simpson_weights(n: int) -> np.ndarray:
    """Composite Simpson weights on [0, 1] for an odd number of equally spaced points."""
    if n < 3 or n % 2 == 0:
        raise ValueError("Simpson's rule needs an odd number of points >= 3")
    w = np.ones(n)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w / (3.0 * (n - 1))


# ---------------------------------------------------------------- power law, closed forms
def wall_shear_rate_power_law(Q, R, n):
    """Wall shear rate of a power-law melt in a tube, (3n + 1)/n  Q/(pi R^3)."""
    return (3.0 * n + 1.0) / n * np.asarray(Q, dtype=float) / (np.pi * np.asarray(R, dtype=float) ** 3)


def wall_stress_power_law(Q, R, fluid: PowerLaw, T=None):
    """Wall shear stress [Pa] of a power-law melt carrying Q [m^3/s] through a tube of radius R."""
    gd_w = wall_shear_rate_power_law(Q, R, fluid.n)
    return fluid.viscosity(gd_w, T) * gd_w


def capillary_drop_power_law(Q, R, L, fluid: PowerLaw, T=None):
    """Pressure drop [Pa] over a capillary of radius R and length L, power-law melt."""
    return 2.0 * wall_stress_power_law(Q, R, fluid, T) * L / R


def cone_drop_power_law(Q, Re, R0, beta, fluid: PowerLaw, T=None):
    """Pressure drop [Pa] over a cone of half-angle beta [rad] from radius R0 to Re (lubrication)."""
    n = fluid.n
    T = fluid.T_ref if T is None else T
    m_T = fluid.m * fluid.shift(T) ** n
    K = ((3.0 * n + 1.0) * np.asarray(Q, dtype=float) / (n * np.pi)) ** n
    return 2.0 * m_T * K / (3.0 * n * np.tan(beta)) * (Re ** (-3.0 * n) - R0 ** (-3.0 * n))


def velocity_power_law(xi, Q, R, n):
    """Velocity u(xi), xi = r/R, of a power-law melt carrying Q through a tube of radius R."""
    u_mean = Q / (np.pi * R ** 2)
    return u_mean * (3.0 * n + 1.0) / (n + 1.0) * (1.0 - np.abs(np.asarray(xi, dtype=float)) ** (1.0 + 1.0 / n))


# ---------------------------------------------------------------- any flow curve
def rate_function(tau_w, fluid, T=None, n_points: int = 201):
    """Phi(tau_w) = int_0^1 xi^2 gd(tau_w xi) dxi by Simpson's rule; Q = pi R^3 Phi."""
    xi = np.linspace(0.0, 1.0, n_points)
    w = simpson_weights(n_points)
    tau_w = np.asarray(tau_w, dtype=float)
    gd = fluid.shear_rate(tau_w[..., None] * xi, T)
    return np.sum(w * xi ** 2 * gd, axis=-1)


def tube_flux(G, R, fluid, T=None, n_points: int = 201):
    """Flow rate [m^3/s] through a tube of radius R at pressure gradient G [Pa/m]."""
    return np.pi * R ** 3 * rate_function(0.5 * np.asarray(G, dtype=float) * R, fluid, T, n_points)


def wall_stress(Q, R, fluid, T=None, n_points: int = 201, n_iter: int = 60):
    """Wall shear stress [Pa] at which a tube of radius R carries Q, for any melt model.

    Bisection on log(tau_w), vectorised over Q and R; Phi increases with tau_w, so the root is
    unique. Written out so that it can be read. Zero flow gives zero stress."""
    Q_arr = np.asarray(Q, dtype=float)
    R_arr = np.asarray(R, dtype=float)
    if np.any(Q_arr < 0.0):
        raise ValueError("flow rate Q must be non-negative")
    if np.any(R_arr <= 0.0):
        raise ValueError("radius R must be positive")
    target = Q_arr / (np.pi * R_arr ** 3)
    pos = target > 0.0
    if not np.any(pos):
        return np.zeros_like(target, dtype=float)
    lo = np.full(target.shape, np.log(1e-2))
    hi = np.full(target.shape, np.log(1e9))
    for _ in range(30):
        too_hi = pos & (rate_function(np.exp(lo), fluid, T, n_points) > target) & (lo > -100.0)
        if not np.any(too_hi):
            break
        lo = np.where(too_hi, lo - 10.0, lo)
    for _ in range(30):
        too_lo = pos & (rate_function(np.exp(hi), fluid, T, n_points) < target) & (hi < 100.0)
        if not np.any(too_lo):
            break
        hi = np.where(too_lo, hi + 10.0, hi)
    span = float(np.max(hi - lo))
    iters = max(n_iter, int(np.ceil(np.log2(max(span, 1.0)) + 54)))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        below = rate_function(np.exp(mid), fluid, T, n_points) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return np.where(pos, np.exp(0.5 * (lo + hi)), 0.0)


def capillary_drop(Q, R, L, fluid, T=None, n_points: int = 201):
    """Pressure drop [Pa] over a capillary of radius R and length L, any melt model."""
    return 2.0 * wall_stress(Q, R, fluid, T, n_points) * L / R


def cone_drop(Q, Re, R0, beta, fluid, T=None, n_points: int = 201, n_cone: int = 101):
    """Pressure drop [Pa] over a cone (lubrication), any melt model: Simpson's rule in ln r."""
    Q_arr = np.asarray(Q, dtype=float)
    u = np.linspace(np.log(Re), np.log(R0), n_cone)
    w = simpson_weights(n_cone) * (u[-1] - u[0])
    tau = wall_stress(Q_arr[..., None], np.exp(u), fluid, T, n_points)
    return 2.0 / np.tan(beta) * np.sum(w * tau, axis=-1)


def velocity(xi, Q, R, fluid, T=None, n_points: int = 401):
    """Velocity u(xi), xi = r/R, for any melt model (cumulative trapezoid from the wall)."""
    tau_w = float(wall_stress(Q, R, fluid, T))
    s = np.linspace(0.0, 1.0, n_points)
    gd = fluid.shear_rate(tau_w * s, T)
    seg = 0.5 * (gd[1:] + gd[:-1]) * (s[1] - s[0])
    u = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) * R
    return np.interp(np.abs(np.asarray(xi, dtype=float)), s, u)


# ---------------------------------------------------------------- the nozzle
@dataclass(frozen=True)
class Nozzle:
    """A printer nozzle: a bore of radius R0, a cone of half-angle beta_deg, a capillary D x L."""
    D: float = 0.4e-3        # capillary (orifice) diameter [m]
    L: float = 0.6e-3        # capillary length [m]
    R0: float = 1.0e-3       # bore radius at the top of the cone [m]
    beta_deg: float = 59.0   # cone half-angle [degrees]; 59 for a 118-degree drill point

    def __post_init__(self):
        if not 0.0 < self.D / 2 < self.R0:
            raise ValueError("the capillary must be narrower than the bore")
        if not self.L > 0.0:
            raise ValueError("the capillary length must be positive")
        if not 0.0 < self.beta_deg < 90.0:
            raise ValueError("the cone half-angle must lie between 0 and 90 degrees")

    @property
    def Re(self):
        """Capillary radius [m]."""
        return 0.5 * self.D

    @property
    def beta(self):
        """Cone half-angle [rad]."""
        return np.radians(self.beta_deg)

    @property
    def cone_length(self):
        """Axial length of the cone [m]."""
        return (self.R0 - self.Re) / np.tan(self.beta)

    def drops(self, Q, fluid, T=None):
        """(capillary, cone) pressure drops [Pa] at flow rate Q [m^3/s]."""
        if isinstance(fluid, PowerLaw):
            return (capillary_drop_power_law(Q, self.Re, self.L, fluid, T),
                    cone_drop_power_law(Q, self.Re, self.R0, self.beta, fluid, T))
        return (capillary_drop(Q, self.Re, self.L, fluid, T),
                cone_drop(Q, self.Re, self.R0, self.beta, fluid, T))

    def pressure(self, Q, fluid, T=None):
        """Total pressure drop [Pa] over cone and capillary."""
        return sum(self.drops(Q, fluid, T))

    def force(self, Q, fluid, T=None, Rf=0.875e-3):
        """Force [N] on a filament of radius Rf that pushes the melt through the nozzle."""
        return self.pressure(Q, fluid, T) * np.pi * Rf ** 2
