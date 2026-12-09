"""Regression tests covering numerical stability, edge cases, and input validation across meltprint."""
from __future__ import annotations

import warnings
import numpy as np
import pytest

import meltprint as mp
from meltprint import (
    CarreauYasuda,
    CrossWLF,
    Drive,
    Filament,
    HotEnd,
    Nozzle,
    PowerLaw,
    Rod,
    arrhenius_shift,
    contact,
    cooling,
    heating,
    nozzle,
    reference,
    road,
    speed,
    strand,
    warping,
    welding,
)

PLA = CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6, T_ref=210.0, E_R=10000.0)
NEWT = PowerLaw(m=500.0, n=1.0, T_ref=210.0, E_R=0.0)
COOGAN_ABS = CrossWLF(D1=7.5e12, A1=31.8, A2=51.6, T_star=111.85, tau_star=4.93e5, n=0.131)


def test_finite_bi_unmelted_rim_contact_force_and_flow_limits():
    """When Bi is finite and core_state returns xi_s == 1.0, contact_force and flow_limits stay finite."""
    rod = Rod(0.5)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        F, st = contact.contact_force(20e-9, 210.0, PLA, rod=rod)
        assert st["xi_s"] == 1.0
        assert np.isfinite(F) and F > 0.0
        assert np.isfinite(st["film"]) and np.isfinite(st["p_core_edge"])

        # Newtonian film with Rs == Rf agrees with exact closed form to 2nd order
        U, delta, Rf, Re, mu = 20e-9 / (np.pi * 0.875e-3**2), 20e-6, 0.875e-3, 0.2e-3, 50.0
        rr, P = contact.film_pressure(Rf, U, delta, Rf, Re, PowerLaw(m=mu, n=1.0), 210.0, n_r=401)
        f = P * 2.0 * np.pi * rr**2
        F_num = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(np.log(rr)))
        F_exact = contact.film_force_newtonian(U, delta, Rf, Rf, Re, mu)
        assert F_num == pytest.approx(F_exact, rel=1e-5)

        lim = speed.flow_limits(Filament("PLA", PLA), HotEnd(Bi=0.5), Drive())
        assert np.isfinite(lim.Q_force) and lim.Q_force > 0.0
        assert lim.binding in ("melting", "gear", "buckling")
    assert len(rec) == 0


def test_slit_gradient_zero_and_validation():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        g = contact.slit_gradient(np.array([0.0, 1e-5]), 1e-4, PLA, 210.0)
    assert g[0] == 0.0 and np.isfinite(g[1]) and g[1] > 0.0
    assert len(rec) == 0
    with pytest.raises(ValueError):
        contact.slit_gradient(-1e-6, 1e-4, PLA)
    with pytest.raises(ValueError):
        contact.slit_gradient(1e-6, 0.0, PLA)


def test_root_log_rejects_nonfinite():
    with pytest.raises(ValueError):
        speed._root_log(lambda x: np.nan, 0.0, 1.0, 1e-6)


def test_film_thickness_validation():
    with pytest.raises(ValueError):
        contact.film_thickness(0.0, 210.0, 100.0)
    with pytest.raises(ValueError):
        contact.film_thickness(1e-3, 160.0, 100.0, T_star=170.0)
    with pytest.raises(ValueError):
        contact.film_thickness(1e-3, 210.0, 175.0, T_star=170.0)


def test_draw_power_law_newtonian_limit_and_cancellation():
    z = np.array([0.0, 0.005, 0.01])
    Fn, un = strand.draw_newtonian(5e-9, 0.04, 4.0, 0.01, 500.0, z=z)
    F1, u1 = strand.draw_power_law(5e-9, 0.04, 4.0, 0.01, 500.0, 1.0, z=z)
    assert F1 == pytest.approx(Fn, rel=1e-14)
    assert np.allclose(u1, un, rtol=1e-14)
    # Near n = 1 avoids catastrophic cancellation
    Fc, uc = strand.draw_power_law(5e-9, 0.04, 4.0, 0.01, 500.0, 1.0 - 1e-11, z=z)
    assert Fc == pytest.approx(Fn, rel=1e-9)
    assert np.allclose(uc, un, rtol=1e-9)
    # D = 1 returns zero tension cleanly
    Fd1, ud1 = strand.draw_power_law(5e-9, 0.04, 1.0, 0.01, 500.0, 0.4, z=z)
    assert Fd1 == 0.0 and np.allclose(ud1, 0.04)


def test_draw_strand_edge_cases_and_swell_ratio_type():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        F, z, u, T = strand.draw_strand(5e-9, 0.04, 1.0, 0.01, PLA, 210.0, h_c=50.0)
    assert F == 0.0 and np.allclose(u, 0.04) and T[-1] < 210.0
    assert len(rec) == 0
    with pytest.raises(ValueError):
        strand.draw_strand(5e-9, 0.04, 0.5, 0.01, PLA, 210.0)
    with pytest.raises(TypeError):
        strand.swell_ratio(5e-9, 0.2e-3, NEWT, 210.0)
    with pytest.raises(TypeError):
        strand.swell_ratio(5e-9, 0.2e-3, COOGAN_ABS, 250.0)


def test_cross_wlf_vogel_guard_and_overflow_safety():
    T_vogel = COOGAN_ABS.T_star - COOGAN_ABS.A2
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        assert COOGAN_ABS.eta0(T_vogel) == np.inf
        assert COOGAN_ABS.eta0(T_vogel - 20.0) == np.inf
        assert COOGAN_ABS.viscosity(100.0, T_vogel - 20.0) == np.inf
        assert float(COOGAN_ABS.shear_rate(1e6, T_vogel - 20.0)) == 0.0
        # Near-Vogel overflow of eta0 -> glass (0 shear rate, no NaN)
        assert float(COOGAN_ABS.shear_rate(1e6, T_vogel + 1.0)) == 0.0
        # Very large finite eta0 (~1e258 at 63 C) stays finite and accurate
        gd = float(COOGAN_ABS.shear_rate(1e7, 63.0))
        assert np.isfinite(gd) and gd > 0.0
    assert len(rec) == 0


def test_rheology_validation():
    with pytest.raises(ValueError):
        arrhenius_shift(-273.15, 210.0, 10000.0)
    with pytest.raises(ValueError):
        PLA.power_law_at(0.0)
    with pytest.raises(ValueError):
        PLA.power_law_at(-10.0)


def test_nozzle_dynamic_brackets_array_cone_and_length_validation():
    for Qx in (1e-16, 1e-2):
        got = float(nozzle.wall_stress(Qx, 0.2e-3, NEWT))
        exact = float(nozzle.wall_stress_power_law(Qx, 0.2e-3, NEWT))
        assert got == pytest.approx(exact, rel=1e-8)
    with pytest.raises(ValueError):
        nozzle.wall_stress(-1e-9, 0.2e-3, NEWT)
    with pytest.raises(ValueError):
        Nozzle(L=-1e-3)
    Qarr = np.array([2e-9, 5e-9, 10e-9])
    cap, cone = Nozzle().drops(Qarr, PLA, 210.0)
    assert cap.shape == (3,) and cone.shape == (3,)
    assert float(cone[1]) == pytest.approx(float(Nozzle().drops(5e-9, PLA, 210.0)[1]), rel=1e-12)


def test_heating_cooling_welding_road_warping_validation():
    with pytest.raises(ValueError):
        heating.rod_eigenvalues(0.0)
    with pytest.raises(ValueError):
        heating.rod_eigenvalues(-2.0)

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        lp = cooling.layer_profile(np.array([-1e-4, 0.0, 1e-4]), 0.0, 0.2e-3, 210.0, 60.0, 5.8e-8)
        li = cooling.layer_interface(0.0, 0.2e-3, 210.0, 60.0, 5.8e-8)
    assert np.allclose(lp, [60.0, 135.0, 210.0]) and li == pytest.approx(135.0)
    assert len(rec) == 0
    with pytest.raises(ValueError):
        cooling.layer_interface(-1.0, 0.2e-3, 210.0, 60.0, 5.8e-8)

    with pytest.raises(ValueError):
        welding.wlf_shift(150.0, T_ref=50.0, Tg=60.0)
    with pytest.raises(ValueError):
        welding.wlf_log10(0.0, Tg=60.0, c2=51.6)
    with pytest.raises(ValueError):
        welding.healing_isothermal(-1.0, 0.03)

    with pytest.raises(ValueError):
        road.back_pressure(5e-9, 0.2e-3)
    with pytest.raises(ValueError):
        road.road_width(-1.0, 0.2e-3)
    with pytest.raises(ValueError):
        warping.layered_curvature(0.005, -0.2e-3, 5)
    with pytest.raises(ValueError):
        warping.bilayer_curvature(0.005, 0.0, 0.2e-3)
    # Large N must not overflow int32 (Windows/NumPy 1.26) or int64 (N > 2.09e6)
    assert warping.layered_curvature(1.0, 1.0, 3_000_000) == pytest.approx(
        6 * (np.pi**2 / 6 - 1.2020569031595942), rel=1e-5
    )


def test_reference_validation_and_exports():
    assert all(hasattr(reference, name) for name in reference.__all__)
    with pytest.raises(ValueError):
        reference.buckling_load_fd(3.5e9, 1.75e-3, 10e-3, ends="clamped-free", N=40)
    with pytest.raises(ValueError):
        reference.buckling_load_fd(3.5e9, 1.75e-3, 10e-3, ends="invalid", N=40)
    D, R = reference.minor_chain_healing(np.array([0.0, 0.01]), n_chains=500, n_steps=50)
    assert D[0] == 0.0 and R[0] == 0.0 and D[1] > 0.0
    with pytest.raises(ValueError):
        reference.minor_chain_healing(np.array([-0.1, 0.1]), n_chains=100, n_steps=20)
    with pytest.raises(ValueError):
        reference.hele_shaw_nozzle(5e-9, 0.2e-3, 0.05, 500.0, R_e=0.2e-3, R_t=1.0e-3, N=4)
    with pytest.raises(ValueError):
        reference.strip_fe([(0.2e-3, 1.0), (0.2e-3, 1.0)], 50e-3, eps=[0.005], ne_x=20, ne_per_layer=2)


def test_plotting_josey_palette():
    mpl = pytest.importorskip("matplotlib")
    from meltprint import plotting

    assert len(plotting.JOSEY_RGB) == 14
    assert len(plotting.JOSEY_COLORS) == 14
    assert "josey2024" in mpl.colormaps
    for n in (1, 2, 3, 4, 5, 6, 8):
        cols = plotting.palette(n)
        assert len(cols) == n and all(c.startswith("#") and len(c) == 7 for c in cols)
    plotting.use_style()
    assert mpl.rcParams["image.cmap"] == "josey2024"
    assert mp.__version__ == "1.0.0"
