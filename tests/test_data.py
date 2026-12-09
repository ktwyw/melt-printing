"""Checks of the published data used in Chapter 10 (transcribed and digitized files in data/)."""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def read(name):
    with open(DATA / name, encoding="utf-8") as f:
        rows = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(rows))


def test_transcribed_pressures_agree_with_the_tabulated_viscosities():
    """Each raw row of Coogan and Kazmer gives p and eta_a = p R/(2 L gamma_a); they agree to the rounding of p."""
    rows = read("coogan2019_nozzle_pressure.csv")
    assert len(rows) == 108
    for r in rows:
        p = float(r["P_MPa"])
        p_eta = 2 * float(r["eta_app_Pa_s"]) * float(r["shear_rate_app_1_s"]) * float(r["L_mm"]) / 0.265 / 1e6
        if len(r["P_MPa"].split(".")[1]) == 1:          # p given to 0.1 MPa
            assert abs(p_eta - p) <= 0.051
        else:                                           # p to 0.01 MPa; eta and gamma_a rounded too
            assert abs(p_eta - p) <= max(0.006, 0.03 * p)


def test_digitized_feed_velocities_reproduce_the_tabulated_range():
    """Edwards et al. (2019) give 0.23-3.44 mm/s (ABS) and 0.4-3.69 mm/s (PLA) for the 0.35 mm nozzle."""
    rows = read("mackay2017_failure_feed_velocity.csv")
    for pol, lo, hi in (("ABS", 0.23, 3.44), ("PLA", 0.40, 3.69)):
        v = [float(r["Vf_mm_s"]) for r in rows if r["polymer"] == pol and r["d_mm"] == "0.35"]
        assert abs(min(v) - lo) <= 0.05 and abs(max(v) - hi) <= 0.05


def test_digitized_weld_temperatures_fall_and_order_with_extrusion_temperature():
    rows = read("seppala2017_weld_temperature.csv")
    T = np.array([[float(r[f"W1_{x}C"]) for x in (210, 230, 250, 270)] for r in rows])
    assert np.all(np.diff(T[:, 0]) < 1.0)                 # falls, apart from reading noise
    assert np.all(T[0, :-1] < T[0, 1:])                   # hotter extrusion, hotter weld at first
