"""Generate three synchronized physics animations (GIFs) for the README,
powered directly by meltprint's solvers and the Josey et al. (2024) colormap.

Outputs (written to docs/images/):
    hotend_melting.gif   Part I (Chapters 1-4): cold solid core piercing the heated
                         block above Q_melt and driving the push force into the 40 N wall.
    nozzle_squeeze.gif   Part II (Chapter 5): 2D Hele-Shaw pressure field under a moving
                         nozzle as the dry crescent opens ahead above Lambda = 1.
    road_welding.gif     Part III (Chapters 7-8): 2D cooling of a freshly laid PLA road
                         coupled to interface temperature and interlayer weld healing.

Run from the repository root:
    python scripts/make_animations.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import splu

from meltprint import CarreauYasuda
from meltprint.contact import contact_force, core_state, film_thickness
from meltprint.cooling import layer_interface
from meltprint.heating import Rod, bessel_j, melting_limit
from meltprint.plotting import COLORS, JOSEY_CMAP, use_style
from meltprint.reference import hele_shaw_nozzle, road_conduction_fv
from meltprint.road import squeeze_newtonian
from meltprint.welding import T_G, healing

OUT_DIR = ROOT / "docs" / "images"


def _fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")


def _save_gif(frames: list[Image.Image], path: pathlib.Path, duration_ms: int = 85,
              start_hold: int = 6, end_hold: int = 16, colors: int = 128) -> None:
    """Save crisp, speckle-free scientific GIF using global/per-frame adaptive palettes."""
    all_frames = [frames[0]] * start_hold + frames + [frames[-1]] * end_hold
    # Build a shared palette from a montage of sampled frames so colormaps stay smooth without flicker
    sample_idx = np.linspace(0, len(frames) - 1, min(12, len(frames)), dtype=int)
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * len(sample_idx)))
    for k, idx in enumerate(sample_idx):
        strip.paste(frames[int(idx)], (0, k * h))
    master_pal = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    quantized = [f.quantize(palette=master_pal, dither=Image.Dither.NONE) for f in all_frames]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} kB, {len(all_frames)} frames)")


# ---------------------------------------------------------------------------
# 1. Hero GIF: Hot-end melting & the wall of force (Part I, Chapters 1-4)
# ---------------------------------------------------------------------------
def make_hotend_melting() -> None:
    use_style()
    plt.rcParams.update({"figure.constrained_layout.use": False, "figure.dpi": 130, "font.size": 9.0, "axes.labelsize": 9.5})

    pla = CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6, T_ref=210.0, E_R=10000.0)
    rho, cp, k = 1240.0, 1800.0, 0.13
    alpha = k / (rho * cp)
    Rf, Re, L, T0, Tw, T_star = 0.875e-3, 0.2e-3, 15e-3, 25.0, 210.0, 170.0
    grip = 40.0
    rod = Rod()
    Qm = melting_limit(Tw, T0=T0, T_star=T_star, L=L, alpha=alpha, rod=rod)

    # Precompute force curve accurately on a dense grid, then interpolate smoothly for frames
    Q_curve = np.concatenate([
        np.linspace(0.8e-9, 0.99 * Qm, 12),
        np.linspace(Qm, 14.0e-9, 26),
    ])
    F_curve = np.array([contact_force(q, Tw, pla, Rf=Rf, D=2 * Re, T0=T0, T_star=T_star,
                                      L=L, rho=rho, cp=cp, k=k, rod=rod, n_r=201)[0] for q in Q_curve])
    Q_slip = float(np.interp(np.log(grip), np.log(F_curve), Q_curve))

    # Precompute Bessel matrix on radial grid once for blazingly fast 2D (r, z) frames
    nr, nz = 81, 120
    xi_half = np.linspace(0.0, 1.0, nr)
    J0 = bessel_j(0, np.outer(xi_half, rod.lam))
    z_grid = np.linspace(0.0, L, nz)
    r_full = np.concatenate([-xi_half[:0:-1], xi_half]) * Rf * 1e3   # mm, symmetric [-0.875, +0.875]
    R_mm, Z_mm = np.meshgrid(r_full, z_grid * 1e3)

    # Sweep Q smoothly with extra temporal resolution across Q_melt -> Q_slip
    Q_frames = np.concatenate([
        np.linspace(1.5e-9, Qm, 24, endpoint=False),
        np.linspace(Qm, Q_slip, 28, endpoint=False),
        np.linspace(Q_slip, 13.5e-9, 14),
    ])

    frames: list[Image.Image] = []
    for q in Q_frames:
        F_now = float(np.exp(np.interp(q, Q_curve, np.log(F_curve))))
        speed_mm_s = q / (0.4e-3 * 0.2e-3) * 1e3
        xs, Tc = core_state(q, Tw, T0, T_star, L, alpha, rod, n_xi=1001)
        U = q / (np.pi * Rf**2)
        delta_um = film_thickness(U, Tw, Tc, T_star, rho, cp, k) * 1e6 if xs > 0 else np.inf

        # 2D temperature field T(r, z) in the heated bore
        Fo_z = np.pi * alpha * z_grid / q
        exp_term = rod.C[None, :] * np.exp(-Fo_z[:, None] * (rod.lam[None, :] ** 2))
        th_half = 1.0 - exp_term @ J0.T
        th_half[0, :] = 0.0
        th_full = np.concatenate([th_half[:, :0:-1], th_half], axis=1)
        T_field = np.clip(T0 + (Tw - T0) * th_full, T0, Tw)

        fig = plt.figure(figsize=(8.4, 3.65))
        gs = GridSpec(1, 2, width_ratios=[1.0, 1.35], wspace=0.28, left=0.08, right=0.97, top=0.87, bottom=0.14)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        # ---- Left panel: filament cross-section inside the heated block (entry at top, nozzle at bottom)
        im = ax.pcolormesh(R_mm, Z_mm, T_field, cmap=JOSEY_CMAP, vmin=T0, vmax=Tw, shading="gouraud")
        # Solid core contour T = T* = 170 C
        ax.contour(R_mm, Z_mm, T_field, levels=[T_star], colors=["white"], linewidths=1.8, linestyles="-")
        ax.contour(R_mm, Z_mm, T_field, levels=[T_star], colors=["#1f1f1f"], linewidths=0.8, linestyles="--")

        # Draw heated block walls & converging nozzle outline below z = 15 mm
        wall_col = "#30343f"
        ax.plot([-Rf * 1e3, -Rf * 1e3], [0, 15.0], color=wall_col, lw=2.2)
        ax.plot([Rf * 1e3, Rf * 1e3], [0, 15.0], color=wall_col, lw=2.2)
        # Flat bottom + orifice silhouette
        left_nozzle = Polygon([(-1.25, 15.0), (-0.20, 15.0), (-0.20, 16.5), (-1.25, 16.5)],
                              facecolor="#d8dce2", edgecolor=wall_col, lw=1.0, zorder=4)
        right_nozzle = Polygon([(0.20, 15.0), (1.25, 15.0), (1.25, 16.5), (0.20, 16.5)],
                               facecolor="#d8dce2", edgecolor=wall_col, lw=1.0, zorder=4)
        ax.add_patch(left_nozzle); ax.add_patch(right_nozzle)
        # Molten jet exiting orifice
        jet_col = COLORS["crimson"] if xs == 0 else COLORS["coral"]
        ax.fill_between([-0.20, 0.20], 15.0, 16.5, color=jet_col, zorder=3)
        # Push arrow at top of filament
        ax.annotate("", xy=(0.0, -0.1), xytext=(0.0, -1.65),
                    arrowprops=dict(arrowstyle="-|>", color=COLORS["cobalt"], lw=2.0, mutation_scale=12))
        ax.text(0.12, -1.1, "$F$", color=COLORS["cobalt"], fontweight="bold", fontsize=9.5, va="center")

        # Regime status pill
        if F_now >= grip:
            badge_txt = f"gear slips!  $R_s/R_f={xs:.2f}$, $\\delta={delta_um:.0f}\\,\\mu$m"
            badge_ec = COLORS["carmine"]
        elif xs > 0.0:
            badge_txt = f"cold core hits bottom  ($\\delta={delta_um:.0f}\\,\\mu$m)"
            badge_ec = COLORS["crimson"]
        else:
            badge_txt = "fully melted before nozzle"
            badge_ec = COLORS["cobalt"]
        ax.text(0.5, 0.04, badge_txt, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.6,
                color="#1a1a1a", fontweight="bold",
                bbox=dict(facecolor="white", edgecolor=badge_ec, lw=1.1, alpha=0.94, boxstyle="round,pad=0.28"),
                zorder=6)

        ax.set_xlim(-1.18, 1.18)
        ax.set_ylim(16.6, -2.0)   # top = entry (z = 0), bottom = nozzle (z = 15 mm)
        ax.set_xlabel("radial position $r$ (mm)")
        ax.set_ylabel("distance into block $z$ (mm)")
        ax.set_title(f"Heated block ($T_w = 210$ °C)\n$Q = {q*1e9:4.1f}$ mm$^3$/s  ({speed_mm_s:3.0f} mm/s)",
                     loc="left", fontsize=9.2)
        cbar = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.065, ticks=[25, 100, 170, 210])
        cbar.ax.tick_params(labelsize=7.5)
        cbar.set_label("$T$ (°C)", fontsize=8.0)

        # ---- Right panel: Push force F(Q) wall
        bx.axvspan(Qm * 1e9, 14.5, color=COLORS["peach"], alpha=0.55, zorder=0)
        Q_molt = Q_curve[Q_curve <= Qm]
        F_molt = F_curve[:len(Q_molt)]
        bx.semilogy(Q_molt * 1e9, F_molt, color=COLORS["cobalt"], lw=2.0, label="molten nozzle force (Ch. 1)", zorder=3)
        bx.semilogy(Q_curve * 1e9, F_curve, color=COLORS["crimson"], lw=2.0, label="contact-melting force (Ch. 3)", zorder=2)
        bx.axvline(Qm * 1e9, color=COLORS["plum"], ls="--", lw=1.1)
        bx.axhline(grip, color="0.45", ls=":", lw=1.2)
        bx.text(Qm * 1e9 + 0.18, 1.35, r"$Q_{\rm melt}=7.93$", color=COLORS["plum"], fontsize=8.0, fontweight="bold")
        bx.text(1.0, grip * 1.15, "gear grip (40 N)", color="0.35", fontsize=8.0)

        # Live cursor
        bx.axvline(q * 1e9, color="0.75", lw=0.9, zorder=1)
        dot_col = COLORS["carmine"] if F_now >= grip else (COLORS["crimson"] if xs > 0 else COLORS["cobalt"])
        bx.semilogy([q * 1e9], [F_now], "o", color=dot_col, mec="white", mew=1.2, ms=7.5, zorder=5)
        bx.text(0.97, 0.08, f"$F = {F_now:5.1f}$ N", transform=bx.transAxes, ha="right", va="bottom",
                fontsize=9.5, fontweight="bold", color=dot_col,
                bbox=dict(facecolor="white", edgecolor=dot_col, lw=1.0, alpha=0.92, boxstyle="round,pad=0.28"))

        bx.set_xlim(0.8, 14.2); bx.set_ylim(1.0, 260.0)
        bx.set_xlabel(r"volume flow $Q$ (mm$^3$/s)")
        bx.set_ylabel("push force $F$ (N)")
        bx.legend(loc="upper left", fontsize=8.0)
        bx.set_title("Wall of force above the melting limit\n1.75 mm PLA, 0.4 mm nozzle, $L = 15$ mm",
                     loc="left", fontsize=9.2)

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "hotend_melting.gif", duration_ms=85, start_hold=6, end_hold=18, colors=128)


# ---------------------------------------------------------------------------
# 2. Part II GIF: Moving nozzle squeeze flow & dry crescent (Chapter 5)
# ---------------------------------------------------------------------------
def make_nozzle_squeeze() -> None:
    use_style()
    plt.rcParams.update({"figure.constrained_layout.use": False, "figure.dpi": 130, "font.size": 9.0, "axes.labelsize": 9.5})

    Q, h, mu = 5e-9, 0.1e-3, 200.0
    R_e, R_t = 0.2e-3, 0.5e-3
    p_full = squeeze_newtonian(Q, h, R_e, R_t, mu)

    lams = np.concatenate([
        np.linspace(0.0, 1.0, 12, endpoint=False),
        np.linspace(1.0, 6.3, 36),
    ])
    vs = lams * Q / (np.pi * h * R_t)
    sols = [hele_shaw_nozzle(Q, h, float(v), mu, R_e=R_e, R_t=R_t, N=64) for v in vs]
    ratios = np.array([s[4] / p_full for s in sols])

    tt = np.linspace(0, 2 * np.pi, 200)
    levels_fill = np.linspace(0.0, 1.0, 21)
    levels_line = [0.05, 0.2, 0.4, 0.6, 0.8]

    frames: list[Image.Image] = []
    for lam, ratio, (xg, yg, P, TH, _) in zip(lams, ratios, sols):
        fig = plt.figure(figsize=(8.4, 3.55))
        gs = GridSpec(1, 2, width_ratios=[1.02, 1.25], wspace=0.28, left=0.08, right=0.97, top=0.86, bottom=0.14)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        Pm = np.ma.masked_invalid(P.T / p_full)
        Pm_wet = np.ma.masked_where(np.isnan(TH.T) | (TH.T < 0.999), Pm)
        ax.contourf(xg * 1e3, yg * 1e3, np.ma.masked_invalid(TH.T), levels=[-0.01, 0.999], colors=["#e6eaef"])
        cf = ax.contourf(xg * 1e3, yg * 1e3, Pm_wet, levels=levels_fill, cmap=JOSEY_CMAP, extend="max")
        ax.contour(xg * 1e3, yg * 1e3, Pm, levels=levels_line, colors="#1f1f1f", linewidths=0.7)
        ax.plot(R_t * 1e3 * np.cos(tt), R_t * 1e3 * np.sin(tt), color="#30343f", lw=1.2)
        ax.plot(R_e * 1e3 * np.cos(tt), R_e * 1e3 * np.sin(tt), color="#30343f", lw=1.0, ls="--")
        # Nozzle travel arrow
        if lam > 0.05:
            alen = min(0.32, 0.12 + 0.04 * lam)
            ax.annotate("", xy=(0.30 + alen, 0.56), xytext=(0.30, 0.56),
                        arrowprops=dict(arrowstyle="-|>", color=COLORS["cobalt"], lw=1.6))
            ax.text(0.28, 0.56, "$v$", ha="right", va="center", color=COLORS["cobalt"],
                    fontweight="bold", fontsize=9.0)
        # Dry region callout once crescent is visible
        if lam > 1.35:
            ax.text(0.41, 0.0, "dry", ha="center", va="center", fontsize=7.5, color="0.35", fontweight="bold")
        ax.set_xlim(-0.62, 0.62); ax.set_ylim(-0.62, 0.62); ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("$x$ (mm)"); ax.set_ylabel("$y$ (mm)")
        ax.set_title(f"Pressure under nozzle face\n$\\Lambda = {lam:4.2f}$  ($v = {lam*Q/(np.pi*h*R_t)*1e3:3.0f}$ mm/s)",
                     loc="left", fontsize=9.2)
        cbar = fig.colorbar(cf, ax=ax, pad=0.03, fraction=0.06, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
        cbar.ax.tick_params(labelsize=7.5)
        cbar.set_label(r"$p / p_{\rm radial}$", fontsize=8.0)

        # ---- Right panel: back-pressure ratio vs Lambda
        bx.axvspan(0.0, 1.0, color=COLORS["ice"], alpha=0.85, zorder=0)
        bx.plot(lams, ratios, color=COLORS["cobalt"], lw=2.0, label="2D Hele-Shaw (Elrod cavitation)")
        bx.axhline(1.0, color="0.55", lw=1.0)
        bx.axvline(1.0, color=COLORS["plum"], ls="--", lw=1.1)
        bx.text(0.48, 0.14, "face full\nof melt", ha="center", va="bottom", fontsize=7.8,
                color=COLORS["indigo"], fontweight="bold")
        bx.text(3.6, 0.14, "dry crescent opens ahead", ha="center", va="bottom", fontsize=7.8,
                color=COLORS["crimson"], fontweight="bold")

        bx.axvline(lam, color="0.78", lw=0.9, zorder=1)
        dot_col = COLORS["cobalt"] if lam <= 1.0 else COLORS["crimson"]
        bx.plot([lam], [ratio], "o", color=dot_col, mec="white", mew=1.2, ms=7.5, zorder=5)
        bx.text(0.97, 0.78, f"$p_b / p_{{\\rm radial}} = {ratio:.2f}$", transform=bx.transAxes,
                ha="right", va="top", fontsize=9.0, fontweight="bold", color=dot_col,
                bbox=dict(facecolor="white", edgecolor=dot_col, lw=1.0, alpha=0.92, boxstyle="round,pad=0.26"))

        bx.set_xlim(0.0, 6.5); bx.set_ylim(0.0, 1.12)
        bx.set_xlabel(r"dimensionless speed $\Lambda = \pi v h R_t / Q$")
        bx.set_ylabel(r"back pressure $p_b / p_{\rm radial}$")
        bx.legend(loc="upper right", fontsize=8.0)
        bx.set_title("Radial bound breaks once dry layer appears\nNewtonian melt, gap $h = 0.10$ mm, $Q = 5$ mm$^3$/s",
                     loc="left", fontsize=9.2)

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "nozzle_squeeze.gif", duration_ms=95, start_hold=6, end_hold=16, colors=128)


# ---------------------------------------------------------------------------
# 3. Part III GIF: 2D road cooling & interlayer weld healing (Chapters 7-8)
# ---------------------------------------------------------------------------
def _road_fv_snapshots(w, h, T0, Ts, Ta=25.0, h_c=20.0, k=0.13, rho=1240.0, cp=1800.0,
                       n_h=20, W=3e-3, H=1.5e-3, stages=None, snap_times=None):
    """Run the exact Crank-Nicolson road_conduction_fv solver while capturing 2D field snapshots."""
    d = h / n_h
    nx = int(round(W / d)); ny_s = int(round(H / d))
    ny = ny_s + n_h
    xc = (np.arange(nx) + 0.5) * d - nx * d / 2
    yc = (np.arange(ny) + 0.5) * d - ny_s * d
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    solid = (Y < 0) | ((Y > 0) & (np.abs(X) < w / 2 + 1e-15))
    road = solid & (Y > 0)
    idx = -np.ones((nx, ny), int)
    idx[solid] = np.arange(solid.sum())
    n = solid.sum()
    g = k
    U = 0.0 if h_c == 0 else 1.0 / (1.0 / h_c + d / (2 * k)) * d
    G_wall = 2 * k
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
                diag += U; b[m] += U * Ta
            elif Y[i, j] < 0:
                diag += G_wall; b[m] += G_wall * Ts
        rows.append(m); cols.append(m); vals.append(diag)
    K = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    C = rho * cp * d * d
    T = np.where(road, T0, Ts)[solid].astype(float)
    ic = (nx // 2 - 1, nx // 2)
    probe = [(idx[i, ny_s - 1], idx[i, ny_s]) for i in ic]

    def field2d(Tv):
        F = np.full((nx, ny), np.nan)
        F[solid] = Tv
        return F

    def ti_now(Tv):
        return float(np.mean([0.5 * (Tv[p] + Tv[q]) for p, q in probe]))

    t = 0.0
    times, Tint = [0.0], [ti_now(T)]
    snaps: list[tuple[float, np.ndarray]] = []
    next_k = 0
    if snap_times is not None and snap_times[0] <= 0.0:
        snaps.append((0.0, field2d(T)))
        next_k = 1
    first = True
    I = identity(n, format="csc")
    for dt, nsteps in stages:
        lu = splu((I * C / dt + 0.5 * K).tocsc())
        if first:
            for _ in range(2):
                T = lu.solve(C / dt * T + 0.5 * b)
                t += 0.5 * dt
            times.append(t); Tint.append(ti_now(T))
            while snap_times is not None and next_k < len(snap_times) and t >= snap_times[next_k] - 1e-12:
                snaps.append((t, field2d(T)))
                next_k += 1
            nsteps -= 1
            first = False
        for _ in range(nsteps):
            T = lu.solve(C / dt * T - 0.5 * (K @ T) + b)
            t += dt
            times.append(t); Tint.append(ti_now(T))
            while snap_times is not None and next_k < len(snap_times) and t >= snap_times[next_k] - 1e-12:
                snaps.append((t, field2d(T)))
                next_k += 1
    return np.array(times), np.array(Tint), xc, yc, snaps


def make_road_welding() -> None:
    use_style()
    plt.rcParams.update({"figure.constrained_layout.use": False, "figure.dpi": 130, "font.size": 9.0, "axes.labelsize": 9.5})

    k, rho, cp = 0.13, 1240.0, 1800.0
    alpha = k / (rho * cp)
    T0, Ts, Ta = 210.0, 60.0, 25.0
    h, w = 0.2e-3, 0.443e-3
    t_rep_ref = 0.03
    stages = [(1e-5, 100), (1e-4, 90), (1e-3, 90), (1e-2, 90), (2e-2, 100)]   # to 3.0 s

    # Log-spaced snapshots from 2 ms to 3.0 s so both early rapid healing and late quench read smoothly
    snap_targets = np.geomspace(2e-3, 3.0, 60)
    t_all, Ti_all, xc, yc, snaps = _road_fv_snapshots(
        w, h, T0, Ts, Ta=Ta, h_c=20.0, k=k, rho=rho, cp=cp, n_h=20, stages=stages, snap_times=snap_targets,
    )
    # Cross-check final field against meltprint.reference.road_conduction_fv
    t_ref, Ti_ref, _, (_, _, F_ref) = road_conduction_fv(w, h, T0, Ts, Ta=Ta, h_c=20.0, n_h=20, stages=stages)
    assert np.allclose(Ti_all, Ti_ref, atol=1e-10)
    assert np.allclose(np.nan_to_num(snaps[-1][1]), np.nan_to_num(F_ref), atol=1e-10)

    Dh_all = healing(t_all, Ti_all, t_rep_ref)
    t_layer_full = np.concatenate([[0.0], np.geomspace(1e-5, 3.0, 400)])
    Ti_layer_full = layer_interface(t_layer_full, h, T0, Ts, alpha)
    Dh_layer_full = healing(t_layer_full, Ti_layer_full, t_rep_ref)
    t_layer = t_layer_full[1:]
    Ti_layer = Ti_layer_full[1:]
    Dh_layer = Dh_layer_full[1:]

    levels_fill = np.linspace(59.0, 211.0, 31)
    levels_line = [75, 90, 110, 130, 150, 180]

    frames: list[Image.Image] = []
    for t_now, F2d in snaps:
        Ti_now = float(np.interp(t_now, t_all, Ti_all))
        Dh_now = float(np.interp(t_now, t_all, Dh_all))

        fig = plt.figure(figsize=(8.6, 3.85))
        gs = GridSpec(2, 2, width_ratios=[1.12, 1.15], height_ratios=[1, 1],
                      wspace=0.28, hspace=0.14, left=0.08, right=0.97, top=0.87, bottom=0.13)
        ax = fig.add_subplot(gs[:, 0])
        bx1 = fig.add_subplot(gs[0, 1])
        bx2 = fig.add_subplot(gs[1, 1], sharex=bx1)

        # ---- Left panel: 2D temperature field in the road + substrate
        F_clean = np.clip(F2d.T, 59.5, 210.5)
        cf = ax.contourf(xc * 1e3, yc * 1e3, F_clean, levels=levels_fill, cmap=JOSEY_CMAP)
        ax.contour(xc * 1e3, yc * 1e3, F_clean, levels=levels_line, colors="#1f1f1f", linewidths=0.6, alpha=0.75)
        ax.plot([-w / 2 * 1e3, -w / 2 * 1e3, w / 2 * 1e3, w / 2 * 1e3], [0, h * 1e3, h * 1e3, 0],
                color="#262830", lw=1.2)
        ax.axhline(0.0, color="#262830", lw=1.0)
        # Mark weld interface probe at (0, 0)
        ax.plot([0.0], [0.0], "o", color="white", mec=COLORS["carmine"], mew=1.4, ms=5.5, zorder=6)
        ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.52, 0.30); ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("$x$ (mm)"); ax.set_ylabel("$y$ (mm)")
        ax.set_title(f"Single road cooling on $60$ °C layer\n$t = {t_now:5.3f}$ s   ($h_c = 20$ W/m$^2$K)",
                     loc="left", fontsize=9.2)
        cbar = fig.colorbar(cf, ax=ax, pad=0.03, fraction=0.052, shrink=0.76, ticks=[60, 100, 135, 170, 210])
        cbar.ax.tick_params(labelsize=7.5)
        cbar.set_label("$T$ (°C)", fontsize=8.0)

        # ---- Top right: Interface temperature Ti(t)
        bx1.semilogx(t_layer, Ti_layer, color=COLORS["salmon"], lw=1.8, ls="--", label="whole layer (1D)")
        bx1.semilogx(t_all[1:], Ti_all[1:], color=COLORS["cobalt"], lw=2.0, label="single road (2D)")
        bx1.axhline(100.0, color="0.6", ls=":", lw=1.0)
        bx1.axvline(t_now, color="0.75", lw=0.9)
        bx1.semilogx([t_now], [Ti_now], "o", color=COLORS["cobalt"], mec="white", mew=1.1, ms=6.5, zorder=5)
        bx1.set_xlim(1e-3, 3.0); bx1.set_ylim(55, 148)
        bx1.set_ylabel(r"$T_i$ (°C)")
        bx1.tick_params(labelbottom=False)
        bx1.legend(loc="lower left", fontsize=7.5)
        bx1.text(0.97, 0.88, f"$T_i = {Ti_now:5.1f}$ °C", transform=bx1.transAxes, ha="right", va="top",
                 fontsize=8.3, fontweight="bold", color=COLORS["cobalt"])
        bx1.set_title("Interface quenches — weld freezes at $D_h = 0.37$", loc="left", fontsize=9.2)

        # ---- Bottom right: Interlayer weld healing Dh(t)
        bx2.semilogx(t_layer, Dh_layer, color=COLORS["salmon"], lw=1.8, ls="--")
        bx2.semilogx(t_all[1:], Dh_all[1:], color=COLORS["crimson"], lw=2.0)
        bx2.axvline(t_now, color="0.75", lw=0.9)
        bx2.semilogx([t_now], [Dh_now], "o", color=COLORS["crimson"], mec="white", mew=1.1, ms=6.5, zorder=5)
        status = "welding active" if Ti_now > 105.0 else ("slowing..." if Ti_now > T_G + 20 else "weld frozen")
        st_col = COLORS["crimson"] if Ti_now > 105.0 else COLORS["plum"]
        bx2.text(0.97, 0.14, f"$D_h = {Dh_now:.2f}$  ({status})", transform=bx2.transAxes, ha="right", va="bottom",
                 fontsize=8.2, fontweight="bold", color=st_col,
                 bbox=dict(facecolor="white", edgecolor=st_col, lw=0.9, alpha=0.92, boxstyle="round,pad=0.22"))
        bx2.set_xlim(1e-3, 3.0); bx2.set_ylim(0.0, 0.52)
        bx2.set_xlabel("time after laying $t$ (s)")
        bx2.set_ylabel("healing $D_h$")

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "road_welding.gif", duration_ms=90, start_hold=6, end_hold=18, colors=128)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_hotend_melting()
    make_nozzle_squeeze()
    make_road_welding()


if __name__ == "__main__":
    main()
