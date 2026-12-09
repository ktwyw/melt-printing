"""Which limit sets the print speed? (Chapter 4)

A printer can push a filament only as hard as the weaker of two links allows: the grip of the drive
gear, and the Euler load at which the filament buckles in the free length between the gear and the
hot end. The largest flow rate is then the smaller of

    the melting limit of Chapter 2, at which the axis of the filament just reaches T*, and
    the force limit, at which the force of Chapter 3 reaches what the filament can carry.

The classes below hold the inputs: a `Filament` (its melt, thermal properties, melting criterion
and stiffness), a `HotEnd` (heated length, block temperature, contact, nozzle) and a `Drive`
(grip of the gear, free length and end condition of the filament).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .contact import contact_force
from .heating import Rod, melting_limit


@dataclass(frozen=True)
class Filament:
    """A filament: its melt model, thermal properties, melting criterion and stiffness."""
    name: str
    melt: object                    # a melt model with viscosity() and shear_rate()
    rho: float = 1240.0             # density [kg/m3]
    cp: float = 1800.0              # heat capacity [J/(kg K)]
    k: float = 0.13                 # thermal conductivity [W/(m K)]
    T_star: float = 170.0           # axis temperature taken as melted [C]
    E: float = 3.5e9                # Young's modulus of the solid filament [Pa]
    d: float = 1.75e-3              # diameter [m]

    @property
    def alpha(self):
        """Thermal diffusivity [m2/s]."""
        return self.k / (self.rho * self.cp)


@dataclass(frozen=True)
class HotEnd:
    """Heated block and nozzle."""
    T_w: float = 210.0              # block temperature [C]
    L: float = 15e-3                # heated length [m]
    Bi: float = np.inf              # Biot number of the contact between bore and filament
    D: float = 0.4e-3               # orifice diameter [m]
    Lc: float = 0.6e-3              # capillary length [m]
    T0: float = 25.0                # entry temperature [C]


@dataclass(frozen=True)
class Drive:
    """Drive gear and the free length of filament between the gear and the hot end."""
    grip: float = 40.0              # force the gear transmits before it slips [N]
    L_free: float = 10e-3           # unsupported length of filament [m]
    K: float = 0.5                  # effective-length factor: 0.5 clamped-clamped, 0.699 clamped-pinned, 1 pinned-pinned


def euler_load(E, d, L_free, K=0.5):
    """Euler buckling load [N] of a filament of diameter d over a free length L_free: pi^2 E I/(K L)^2."""
    I = np.pi * d ** 4 / 64.0
    return np.pi ** 2 * E * I / (K * L_free) ** 2


def push_force(Q, fil: Filament, hot: HotEnd, rod: Rod | None = None, n_r: int = 201):
    """Force [N] needed to push the filament at flow rate Q (Chapter 3, flat bottom)."""
    return contact_force(Q, hot.T_w, fil.melt, Rf=fil.d / 2, D=hot.D, Lc=hot.Lc, T0=hot.T0,
                         T_star=fil.T_star, L=hot.L, rho=fil.rho, cp=fil.cp, k=fil.k, rod=rod, n_r=n_r)[0]


@dataclass
class Limits:
    """The limits of one printer and filament."""
    Q_melt: float                   # melting limit [m3/s]
    F_allow: float                  # force the filament can carry [N]
    cause: str                      # "gear" or "buckling": which link is weaker
    Q_force: float                  # flow at which the push force reaches F_allow [m3/s]
    details: dict = field(default_factory=dict)

    @property
    def Q_max(self):
        """Largest flow that is both melted and pushed [m3/s]."""
        return min(self.Q_melt, self.Q_force)

    @property
    def binding(self):
        """Which limit sets the largest flow."""
        return "melting" if self.Q_melt <= self.Q_force else self.cause


def flow_limits(fil: Filament, hot: HotEnd, drive: Drive, Q_lo: float = 0.1e-9, Q_hi: float = 60e-9,
                rtol: float = 1e-6) -> Limits:
    """Melting limit, force limit and the one that binds.

    The push force increases with the flow rate, so the force limit is the single root of
    F(Q) = F_allow between Q_lo and Q_hi, found on ln Q by the Illinois method (`_root_log`), with the
    melting limit as one end of the bracket. It is 0 if even Q_lo needs more force, and infinite if
    Q_hi needs less."""
    rod = Rod(hot.Bi)
    Q_melt = melting_limit(hot.T_w, T0=hot.T0, T_star=fil.T_star, L=hot.L, alpha=fil.alpha, rod=rod)
    P = euler_load(fil.E, fil.d, drive.L_free, drive.K)
    F_allow, cause = (drive.grip, "gear") if drive.grip <= P else (P, "buckling")
    # ln(F/F_allow) is nearly straight in ln Q above the melting limit, where the root usually lies;
    # the melting limit itself is a good first bracket point
    g = lambda x: np.log(push_force(np.exp(x), fil, hot, rod) / F_allow)
    x_m = np.log(Q_melt)
    g_m = g(x_m)
    if g_m < 0:
        Q_force = _root_log(g, x_m, np.log(Q_hi), rtol, fa=g_m)
    else:
        Q_force = _root_log(g, np.log(Q_lo), x_m, rtol, fb=g_m)
    return Limits(Q_melt=Q_melt, F_allow=F_allow, cause=cause, Q_force=Q_force,
                  details={"euler": P, "grip": drive.grip})


def _root_log(f, a, b, rtol, fa=None, fb=None):
    """Root of an increasing function f on [a, b] by the Illinois variant of regula falsi.

    Returns exp(root): the root is sought in ln Q. Returns 0 if f(a) > 0 and inf if f(b) < 0.
    Like bisection it keeps the root bracketed; unlike bisection it converges superlinearly.
    Stops when a step changes the estimate by less than rtol."""
    fa = f(a) if fa is None else fa
    fb = f(b) if fb is None else fb
    if not (np.isfinite(fa) and np.isfinite(fb)):
        raise ValueError("bracket endpoints must evaluate to finite values")
    if fa > 0:
        return 0.0
    if fb < 0:
        return np.inf
    side, c = 0, a
    for _ in range(100):
        if fb == fa:
            break
        c_old, c = c, (a * fb - b * fa) / (fb - fa)
        fc = f(c)
        if not np.isfinite(fc):
            raise ValueError("function returned a non-finite value during root finding")
        if fc > 0:
            b, fb = c, fc
            if side == -1:
                fa *= 0.5
            side = -1
        else:
            a, fa = c, fc
            if side == 1:
                fb *= 0.5
            side = 1
        if abs(c - c_old) < rtol or fc == 0:
            break
    return float(np.exp(c))


def print_speed(Q, width=0.4e-3, height=0.2e-3):
    """Nozzle travel speed [m/s] that a volume flow Q fills with a road of the given width and height."""
    return Q / (width * height)
