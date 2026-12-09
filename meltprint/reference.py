"""Reference solutions used in the checks of the notebooks (these need SciPy).

    rate_function_adaptive   the Rabinowitsch integral by adaptive quadrature (scipy.integrate.quad)
    tube_fv                  finite-volume solution of the momentum equation in a tube, viscosity
                             iterated from the forward flow curve (never its inverse)
    conical_sink_flow        exact creeping flow of a Newtonian liquid towards the apex of a cone
    cone_lubrication_ratio   exact pressure drop of that flow over the lubrication estimate
    rod_fv                   finite-volume heating of a moving rod, Crank-Nicolson, perfect or imperfect contact
    buckling_load_fd         buckling load and mode of a column by finite differences (NumPy eigenvalues)
    hele_shaw_nozzle         Newtonian melt under a moving nozzle face with a dry layer ahead (finite volumes)
    road_conduction_fv       two-dimensional conduction in a road and the layer below (finite volumes, Crank-Nicolson)
    minor_chain_healing      Monte Carlo of minor chains sliding along their tubes (NumPy)
    strip_fe                 plane-stress finite elements for a layered strip with misfit strains, layer by layer
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded

__all__ = [
    "rate_function_adaptive",
    "tube_fv",
    "conical_sink_flow",
    "cone_lubrication_ratio",
    "rod_fv",
    "buckling_load_fd",
    "hele_shaw_nozzle",
    "road_conduction_fv",
    "minor_chain_healing",
    "strip_fe",
]


def rate_function_adaptive(tau_w, fluid, T=None, rtol=1e-12):
    """Phi(tau_w) = int_0^1 xi^2 gd(tau_w xi) dxi by adaptive Gauss-Kronrod quadrature."""
    f = lambda xi: xi ** 2 * float(fluid.shear_rate(np.array([tau_w * xi]), T)[0])
    return quad(f, 0.0, 1.0, epsabs=0.0, epsrel=rtol, limit=200)[0]


def tube_fv(G, R, fluid, T=None, N=80, tol=1e-12, max_iter=500):
    """Flow rate [m^3/s] in a tube at pressure gradient G by finite volumes.

    Solves -(1/r) d/dr (r eta du/dr) = G on N cells with u(R) = 0 and symmetry on the axis.
    The viscosity is taken from the current shear rate (forward flow curve) and the linear
    problem is solved again until the flow rate stops changing (Picard iteration with
    under-relaxation in log eta). Second order in the cell size."""
    dr = R / N
    rc = (np.arange(N) + 0.5) * dr          # cell centres
    rf = np.arange(N + 1) * dr              # faces
    u = G * (R ** 2 - rc ** 2) / (4.0 * float(fluid.viscosity(1.0, T)))
    log_eta = None
    Q_old = np.inf
    for _ in range(max_iter):
        # shear rate at interior faces and at the wall face
        gd = np.empty(N + 1)
        gd[0] = 0.0
        gd[1:N] = np.abs(np.diff(u)) / dr
        gd[N] = abs(u[-1]) / (0.5 * dr)
        eta_new = np.log(fluid.viscosity(np.maximum(gd, 1e-12), T))
        log_eta = eta_new if log_eta is None else 0.5 * log_eta + 0.5 * eta_new
        eta = np.exp(log_eta)
        # conductances r eta / dr on faces (wall face uses half a cell)
        c = rf * eta / dr
        c[N] = rf[N] * eta[N] / (0.5 * dr)
        diag = np.zeros(N)
        upper = np.zeros(N)
        lower = np.zeros(N)
        diag += c[1:]           # east faces (including the wall)
        diag[1:] += c[1:N]      # west faces (axis face has r = 0)
        upper[:-1] = -c[1:N]
        lower[1:] = -c[1:N]
        rhs = G * rc * dr
        ab = np.zeros((3, N))
        ab[0, 1:] = upper[:-1]
        ab[1] = diag
        ab[2, :-1] = lower[1:]
        u = solve_banded((1, 1), ab, rhs)
        Q = 2.0 * np.pi * np.sum(u * rc) * dr
        if abs(Q - Q_old) < tol * abs(Q):
            break
        Q_old = Q
    return Q


def conical_sink_flow(alpha):
    """Exact creeping flow towards the apex of a cone of half-angle alpha (Newtonian).

    The radial velocity is v_r = A (cos^2 theta - cos^2 alpha)/r^2 in spherical coordinates
    centred at the apex, with A = -3 Q/[2 pi (1 - c)^2 (1 + 2c)], c = cos(alpha), for a flow
    rate Q towards the apex. Returns the factor J such that the viscous dissipation between
    the spherical surfaces r1 > r2 is  D = (4 pi mu A^2/3) J (r2^-3 - r1^-3)."""
    c = np.cos(alpha)
    integrand = lambda x: 6.0 * (x ** 2 - c ** 2) ** 2 + 2.0 * x ** 2 * (1.0 - x ** 2)
    return quad(integrand, c, 1.0, epsabs=0.0, epsrel=1e-13)[0]


def cone_lubrication_ratio(alpha):
    """Exact pressure drop of Newtonian sink flow in a cone over the lubrication estimate.

    The exact drop is the dissipation divided by the flow rate; the lubrication estimate is
    8 mu Q/(3 pi tan alpha) (R2^-3 - R1^-3) with the wall radius R = r sin(alpha) of each
    spherical surface. Both scale as (r2^-3 - r1^-3), so the ratio depends on alpha only."""
    c = np.cos(alpha)
    J = conical_sink_flow(alpha)
    A_over_Q = 3.0 / (2.0 * np.pi * (1.0 - c) ** 2 * (1.0 + 2.0 * c))
    exact = 4.0 * np.pi * A_over_Q ** 2 * J / 3.0               # per mu Q (r2^-3 - r1^-3)
    lub = 8.0 / (3.0 * np.pi * np.tan(alpha) * np.sin(alpha) ** 3)
    return exact / lub


def rod_fv(Fo_end, Bi=np.inf, N=80, nt=None):
    """Temperature of a rod heated through its surface by finite volumes in r and Crank-Nicolson in time.

    Dimensionless: d theta/d Fo = (1/xi) d/d xi (xi d theta/d xi), theta = 0 at Fo = 0, and at the
    wall either theta = 1 (Bi infinite) or d theta/d xi = Bi (1 - theta). Returns the axis value
    (extrapolated from the two innermost cells) and the area mean. Second order in space and time
    when nt is proportional to N."""
    nt = 5 * N if nt is None else nt
    dx = 1.0 / N
    x = (np.arange(N) + 0.5) * dx
    xf = np.arange(N + 1) * dx
    # wall conductance per unit 'area': series of half a cell and the contact resistance 1/Bi
    gw = 1.0 / (0.5 * dx + (0.0 if not np.isfinite(Bi) else 1.0 / Bi))
    M = np.zeros((N, N))
    c = np.zeros(N)
    for i in range(N):
        if i < N - 1:
            M[i, i] -= xf[i + 1] / dx
            M[i, i + 1] += xf[i + 1] / dx
        else:
            M[i, i] -= xf[N] * gw
            c[i] += xf[N] * gw
        if i > 0:
            M[i, i] -= xf[i] / dx
            M[i, i - 1] += xf[i] / dx
        M[i] /= x[i] * dx
        c[i] /= x[i] * dx
    dt = Fo_end / nt
    eye = np.eye(N)
    A, B = eye - 0.5 * dt * M, eye + 0.5 * dt * M
    th = np.zeros(N)
    for _ in range(nt):
        th = np.linalg.solve(A, B @ th + dt * c)
    centre = th[0] + (th[0] - th[1]) * x[0] ** 2 / (x[1] ** 2 - x[0] ** 2)
    mean = 2.0 * np.sum(th * x) * dx
    return centre, mean


def buckling_load_fd(E, d, L_free, ends="clamped-clamped", N=100):
    """Smallest buckling load [N] and mode of a column by finite differences (NumPy eigenvalues).

    Solves E I w'''' + P w'' = 0 on N - 1 interior points of [0, L] with w = 0 at both ends and
    w' = 0 (clamped) or w'' = 0 (pinned) through ghost points, as the generalized eigenvalue problem
    A w = P B w with A = E I D4 and B = -D2. Second order in the grid spacing.
    ends: "clamped-clamped", "clamped-pinned" (clamped at x = 0) or "pinned-pinned"."""
    if N < 3:
        raise ValueError("N must be at least 3")
    parts = ends.split("-")
    if len(parts) != 2 or any(p not in ("clamped", "pinned") for p in parts):
        raise ValueError(f"unknown end condition {ends!r}; expected combinations of 'clamped' and 'pinned'")
    left, right = parts
    I = np.pi * d ** 4 / 64.0
    h = L_free / N
    n = N - 1
    D2 = (np.diag(-2.0 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)) / h ** 2
    D4 = (np.diag(6.0 * np.ones(n)) + np.diag(-4.0 * np.ones(n - 1), 1) + np.diag(-4.0 * np.ones(n - 1), -1)
          + np.diag(np.ones(n - 2), 2) + np.diag(np.ones(n - 2), -2))
    # ghost point w_{-1} = +w_1 (clamped) or -w_1 (pinned); likewise at the right end
    D4[0, 0] += 1.0 if left == "clamped" else -1.0
    D4[-1, -1] += 1.0 if right == "clamped" else -1.0
    D4 /= h ** 4
    vals, vecs = np.linalg.eig(np.linalg.solve(-D2, E * I * D4))
    vals = np.real(vals)
    i = np.argmin(np.where(vals > 0, vals, np.inf))
    x = np.linspace(0.0, L_free, N + 1)
    w = np.concatenate([[0.0], np.real(vecs[:, i]), [0.0]])
    w /= w[np.argmax(np.abs(w))]
    return float(vals[i]), x, w


def hele_shaw_nozzle(Q, h, v, mu, R_e=0.2e-3, R_t=0.5e-3, N=100, orifice_factor=20.0, max_iter=200):
    """Newtonian melt under a moving nozzle face, with a dry layer ahead (finite volumes, SciPy).

    The face is a disc of radius R_t at the height h above a layer that moves at the speed v in the
    -x direction (the nozzle travels in +x). The flow Q enters through the orifice (radius R_e), where
    the gap is taken orifice_factor times larger so that the pressure there is nearly uniform. In
    each cell of a square grid of N x N cells over the face the depth-integrated flow is the pressure
    flow -h^3/(12 mu) grad p plus the drag flow -(v h/2) theta x, with theta the fraction of the gap
    filled with melt. Cells are either full (theta = 1, p >= 0) or partly filled (p = 0, theta < 1),
    as in the cavitation algorithm of Elrod (1981); outside the face p = 0, and the layer arriving
    ahead of the face is dry (theta = 0). The mass balance of every cell is solved for the unknown of
    each cell (p or theta), and cells are moved between the two sets until no cell changes.
    Returns x, y (cell centres), p, theta (NaN outside the face) and the mean pressure over the
    orifice cells."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    d = 2 * R_t / N
    c = (np.arange(N) + 0.5) * d - R_t
    X, Y = np.meshgrid(c, c, indexing="ij")          # X[i, j] = c[i]: i runs along x
    R = np.hypot(X, Y)
    inside = R < R_t
    orif = R < R_e
    if not np.any(orif):
        raise ValueError("grid N is too coarse to resolve the orifice of radius R_e")
    hp = np.where(orif, orifice_factor * h, h)
    k = hp ** 3 / (12 * mu)                          # pressure conductance of a cell
    idx = -np.ones((N, N), int)
    idx[inside] = np.arange(inside.sum())
    n = inside.sum()
    S = np.where(orif, Q / orif.sum(), 0.0)[inside]  # source spread over the orifice cells
    cd = v * h * d / 2                               # drag flow through one cell face at theta = 1
    full = np.ones(n, bool)
    ii, jj = np.nonzero(inside)
    nbrs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    for _ in range(max_iter):
        rows, cols, vals = [], [], []
        rhs = S.copy()
        for m_, (i, j) in enumerate(zip(ii, jj)):
            # pressure flow to the four neighbours (p = 0 outside the face)
            for di, dj in nbrs:
                a, b = i + di, j + dj
                kn = k[a, b] if 0 <= a < N and 0 <= b < N else h ** 3 / (12 * mu)
                kf = 2 * k[i, j] * kn / (k[i, j] + kn)
                if full[m_]:
                    rows.append(m_); cols.append(m_); vals.append(kf)
                nb = idx[a, b] if 0 <= a < N and 0 <= b < N else -1
                if nb >= 0 and full[nb]:
                    rows.append(m_); cols.append(nb); vals.append(-kf)
            # drag flow: out through the west face with theta of this cell, in through the east face
            if full[m_]:
                rhs[m_] -= cd
            else:
                rows.append(m_); cols.append(m_); vals.append(cd)
            e = idx[i + 1, j] if i + 1 < N else -1
            if e >= 0:
                if full[e]:
                    rhs[m_] += cd
                else:
                    rows.append(m_); cols.append(e); vals.append(-cd)
        A = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
        x = spsolve(A, rhs)
        p = np.where(full, x, 0.0)
        th = np.where(full, 1.0, x)
        new = full.copy()
        new[full & (p < 0)] = False
        new[~full & (th > 1)] = True
        if np.array_equal(new, full):
            break
        full = new
    P = np.full((N, N), np.nan); TH = np.full((N, N), np.nan)
    P[inside] = p; TH[inside] = th
    return c, c, P, TH, float(np.mean(P[orif]))


def road_conduction_fv(w, h, T0, Ts, Ta=25.0, h_c=0.0, k=0.13, rho=1240.0, cp=1800.0, n_h=20,
                       W=3e-3, H=1.5e-3, substrate=True, stages=None):
    """Two-dimensional conduction in a road of width w and height h laid at T0 on a layer at Ts.

    Finite volumes on a square grid with n_h cells across the road height. The substrate is a block of
    width W and depth H below the road, held at Ts on its sides and bottom (substrate=True), or is
    left out, so that the road loses heat only to the air (substrate=False). Every face of the solid
    that meets air loses heat to air at Ta with the coefficient h_c, in series with half a cell of
    conduction. If w >= W the road covers the substrate as a full layer and the sides are insulated.
    Time stepping: Crank-Nicolson, started by two half steps of backward Euler (Rannacher), on the
    stages of constant step given as (dt, n_steps) pairs.
    Returns the times, the temperature at the middle of the interface (substrate=True) or at the
    centre of the road, the mean temperature of the road, and the final field with its grid."""
    from scipy.sparse import coo_matrix, identity
    from scipy.sparse.linalg import splu

    d = h / n_h
    full = substrate and w >= W - 1e-15
    if substrate:
        nx = int(round(W / d)); ny_s = int(round(H / d))
    else:
        nx = int(round(w / d)); ny_s = 0
    ny = ny_s + n_h
    xc = (np.arange(nx) + 0.5) * d - nx * d / 2
    yc = (np.arange(ny) + 0.5) * d - ny_s * d
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    solid = (Y < 0) | ((Y > 0) & (np.abs(X) < w / 2 + 1e-15))
    road = solid & (Y > 0)
    idx = -np.ones((nx, ny), int)
    idx[solid] = np.arange(solid.sum())
    n = solid.sum()
    g = k                                   # conductance between two cells of equal size: k d / d
    U = 0.0 if h_c == 0 else 1.0 / (1.0 / h_c + d / (2 * k)) * d     # to air, per unit length
    G_wall = 2 * k                          # to a held face half a cell away
    rows, cols, vals = [], [], []
    b = np.zeros(n)
    ii, jj = np.nonzero(solid)
    for m, (i, j) in enumerate(zip(ii, jj)):
        diag = 0.0
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, c = i + di, j + dj
            inside = 0 <= a < nx and 0 <= c < ny
            if inside and solid[a, c]:
                rows.append(m); cols.append(idx[a, c]); vals.append(-g); diag += g
            elif inside or (dj == 1 and c == ny):
                diag += U; b[m] += U * Ta          # face to air
            elif substrate and not full and Y[i, j] < 0:
                diag += G_wall; b[m] += G_wall * Ts   # held sides and bottom of the substrate
            elif full and dj == -1:
                diag += G_wall; b[m] += G_wall * Ts   # held bottom; insulated sides
            elif not substrate:
                diag += U; b[m] += U * Ta
        rows.append(m); cols.append(m); vals.append(diag)
    K = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    C = rho * cp * d * d
    T = np.where(road, T0, Ts)[solid].astype(float)
    if stages is None:
        stages = [(1e-5, 100), (1e-4, 90), (1e-3, 90), (1e-2, 90), (2e-2, 100)]
    jr = n_h // 2
    if substrate:
        ic = (nx // 2 - 1, nx // 2)          # the two columns at the middle
        probe = [(idx[i, ny_s - 1], idx[i, ny_s]) for i in ic]
    else:
        probe = [(idx[nx // 2 - 1, jr - 1], idx[nx // 2, jr])]
    road_ids = idx[road]

    def record():
        Ti = np.mean([0.5 * (T[p] + T[q]) for p, q in probe])
        return Ti, T[road_ids].mean()

    t = 0.0
    times, Tint, Tmean = [0.0], [record()[0]], [record()[1]]
    first = True
    I = identity(n, format="csc")
    for dt, nsteps in stages:
        A_cn = (I * C / dt + 0.5 * K).tocsc()
        lu = splu(A_cn)
        if first:                           # Rannacher: two backward-Euler half steps
            for _ in range(2):
                T = lu.solve(C / dt * T + 0.5 * b)
                t += 0.5 * dt
            ti, tm = record(); times.append(t); Tint.append(ti); Tmean.append(tm)
            nsteps -= 1
            first = False
        for _ in range(nsteps):
            T = lu.solve(C / dt * T - 0.5 * (K @ T) + b)
            t += dt
            ti, tm = record(); times.append(t); Tint.append(ti); Tmean.append(tm)
    F = np.full((nx, ny), np.nan); F[solid] = T
    return np.array(times), np.array(Tint), np.array(Tmean), (xc, yc, F)


def minor_chain_healing(tau_out, rate=None, t=None, n_chains=20000, n_steps=4000, seed=1):
    """Degree of healing from a Monte Carlo of minor chains (NumPy).

    Each chain slides along its tube by one-dimensional Brownian motion, with a curvilinear diffusion
    coefficient chosen so that the reptation time L^2/(pi^2 D_c) is one in reduced time. The part of
    the tube it has left, the minor chain, is the range of the motion, capped at the tube length L = 1,
    and its depth of penetration across the interface grows as the square root of its length, so the
    degree of healing is the mean of sqrt(min(range, 1)). Within each step the maximum and the minimum
    of the motion are each sampled from their exact distribution for the Brownian bridge between its
    end points (independently of each other, which matters only when one step sets both).
    Isothermal: the reduced times tau_out (t/t_rep) are reached in n_steps steps of geometric size.
    Along a history: `t` are the sample times and `rate` = 1/t_rep(T(t)) at them; each step then has
    the variance 2 D_c rate dt, and tau_out is ignored. Returns the degree of healing at the
    output times (or at every sample of `t`), and the mean range of the motion, uncapped, whose exact
    value for Brownian motion of variance s^2 is sqrt(8 s^2/pi)."""
    rng = np.random.default_rng(seed)
    Dc = 1.0 / np.pi ** 2
    if t is None:
        tau_out = np.asarray(tau_out, float)
        if np.any(tau_out < 0.0):
            raise ValueError("tau_out must be non-negative")
        pos_tau = tau_out[tau_out > 0.0]
        if pos_tau.size == 0:
            return np.zeros_like(tau_out), np.zeros_like(tau_out)
        grid = np.unique(np.concatenate([[0.0], np.geomspace(pos_tau.min() / 100, pos_tau.max(), n_steps), tau_out]))
        dvar = 2 * Dc * np.diff(grid)
        out_idx = np.searchsorted(grid, tau_out)
    else:
        t = np.asarray(t, float); rate = np.asarray(rate, float)
        dvar = 2 * Dc * 0.5 * (rate[1:] + rate[:-1]) * np.diff(t)
        out_idx = np.arange(len(t))
    x = np.zeros(n_chains); hi = np.zeros(n_chains); lo = np.zeros(n_chains)
    D = np.zeros(len(dvar) + 1)
    R = np.zeros(len(dvar) + 1)
    for i, v in enumerate(dvar):
        s = np.sqrt(v)
        x1 = x + s * rng.standard_normal(n_chains)
        dx = x1 - x
        hi = np.maximum(hi, 0.5 * (x + x1 + np.sqrt(dx ** 2 - 2 * v * np.log(rng.random(n_chains)))))
        lo = np.minimum(lo, 0.5 * (x + x1 - np.sqrt(dx ** 2 - 2 * v * np.log(rng.random(n_chains)))))
        x = x1
        D[i + 1] = np.mean(np.sqrt(np.minimum(hi - lo, 1.0)))
        R[i + 1] = np.mean(hi - lo)
    return D[out_idx], R[out_idx]


def strip_fe(layers, L, eps, E=1.0, nu=0.36, ne_x=200, ne_per_layer=4, sequential=False):
    """Plane-stress finite elements (bilinear quadrilaterals) for a strip of stacked layers (SciPy).

    layers: list of (thickness, modulus factor) from the bottom up. eps: misfit strain of each layer,
    applied as an isotropic in-plane eigenstrain (a list, one value per layer). Half the strip is
    modelled, 0 <= x <= L/2, with symmetry at x = 0 (u = 0) and v = 0 at the bottom node on it.
    sequential=False: all layers present, all misfits applied at once. sequential=True: layers are
    added one at a time, each stress-free, and the misfit of the newest layer is applied to the
    stack built so far; the displacements add up (small deformation).
    A positive misfit is a shrinkage of that layer. Returns the curvature fitted to the bottom surface
    over the middle half of the strip, the node coordinates, the displacement and, when all misfits
    are applied at once, the stresses (sxx, syy, sxy) at the element centres (None otherwise)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    if len(eps) != len(layers):
        raise ValueError("eps must have one entry per layer")
    hs = np.array([lay[0] for lay in layers]); Es = np.array([lay[1] for lay in layers]) * E
    nl = len(layers)
    ny = nl * ne_per_layer
    xs = np.linspace(0.0, L / 2, ne_x + 1)
    ys = np.concatenate([[0.0]] + [np.sum(hs[:i]) + hs[i] * np.arange(1, ne_per_layer + 1) / ne_per_layer
                                   for i in range(nl)])
    nx1, ny1 = ne_x + 1, ny + 1
    node = lambda i, j: j * nx1 + i
    gp = np.array([-1, 1]) / np.sqrt(3)

    def element(i, j):
        x0, x1, y0, y1 = xs[i], xs[i + 1], ys[j], ys[j + 1]
        a, b = (x1 - x0) / 2, (y1 - y0) / 2
        ids = [node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)]
        return a, b, ids

    def Bmat(xi, eta, a, b):
        dN_dxi = np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)]) / 4
        dN_deta = np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]) / 4
        dx, dy = dN_dxi / a, dN_deta / b
        B = np.zeros((3, 8))
        B[0, 0::2] = dx; B[1, 1::2] = dy; B[2, 0::2] = dy; B[2, 1::2] = dx
        return B

    lay_of_row = np.repeat(np.arange(nl), ne_per_layer)
    ndof = 2 * nx1 * ny1
    u_total = np.zeros(ndof)

    def solve(active, eig):
        rows, cols, vals = [], [], []
        f = np.zeros(ndof)
        for j in range(ny):
            l = lay_of_row[j]
            if l >= active:
                continue
            Dm = Es[l] / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
            e0 = -eig[l] * np.array([1.0, 1.0, 0.0])        # a misfit eps means shrinkage
            for i in range(ne_x):
                a, b, ids = element(i, j)
                dofs = np.ravel([[2 * n_, 2 * n_ + 1] for n_ in ids])
                Ke = np.zeros((8, 8)); fe = np.zeros(8)
                for xi in gp:
                    for eta in gp:
                        B = Bmat(xi, eta, a, b)
                        Ke += B.T @ Dm @ B * a * b
                        fe += B.T @ Dm @ e0 * a * b
                rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
                rows.append(rr.ravel()); cols.append(cc.ravel()); vals.append(Ke.ravel())
                f[dofs] += fe
        rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
        K = coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
        top = active * ne_per_layer
        used = np.zeros(ndof, bool)
        for j in range(top + 1):
            for i in range(nx1):
                used[2 * node(i, j)] = used[2 * node(i, j) + 1] = True
        fixed = np.zeros(ndof, bool)
        for j in range(top + 1):
            fixed[2 * node(0, j)] = True            # symmetry: u = 0 at x = 0
        fixed[2 * node(0, 0) + 1] = True            # v = 0 at the bottom of the symmetry line
        free = used & ~fixed
        u = np.zeros(ndof)
        u[free] = spsolve(K[free][:, free].tocsc(), f[free])
        return u

    if sequential:
        for k in range(2, nl + 1):
            eig = np.zeros(nl); eig[k - 1] = eps[k - 1]
            u_total += solve(k, eig)
    else:
        u_total = solve(nl, np.asarray(eps, float))
    v_bot = u_total[1:2 * nx1:2]
    sel = xs <= L / 4
    kappa = np.polyfit(xs[sel] ** 2 / 2, v_bot[sel], 1)[0]     # v = v0 + kappa x^2/2
    if sequential:
        return kappa, (xs, ys), u_total, None
    sig = np.zeros((ny, ne_x, 3))
    for j in range(ny):
        l = lay_of_row[j]
        Dm = Es[l] / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
        e0 = -eps[l] * np.array([1.0, 1.0, 0.0])
        for i in range(ne_x):
            a_, b_, ids = element(i, j)
            dofs = np.ravel([[2 * n_, 2 * n_ + 1] for n_ in ids])
            sig[j, i] = Dm @ (Bmat(0.0, 0.0, a_, b_) @ u_total[dofs] - e0)
    return kappa, (xs, ys), u_total, sig
