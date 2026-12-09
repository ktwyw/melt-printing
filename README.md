<div align="center">

# Printing Molten Plastic — Learning by Computing

**Compute how a filament printer pushes, melts, lays down and welds a polymer melt, one question per chapter, with every model checked against an independent solution.**

[![tests](https://github.com/ktwyw/melt-printing/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/melt-printing/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/melt-printing/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/melt-printing)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![notebooks](https://img.shields.io/badge/executed%20notebooks-20-orange)](notebooks)
[![code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)

<img src="docs/images/hotend_melting.gif" width="820" alt="Filament melting inside a 210 °C heated block and the resulting push force wall above the melting limit">

*Part I in motion (Chapters 1–4): pushing a 1.75 mm PLA filament faster through a 210 °C hot end drives the unmelted cold core (dashed 170 °C contour) down to the nozzle bottom above the melting limit (7.93 mm³/s), squeezing a thin melt film and sending the push force straight into the 40 N gear-slip wall (`scripts/make_animations.py`).*

</div>

A filament printer is a small extrusion line. A gear pushes a solid filament into a heated block, the melt is forced through a nozzle a few tenths of a millimetre wide, and it is laid down as a road that must cool and weld to the layer below. This book computes each of these steps in executed Jupyter notebooks, on top of a small Python package, `meltprint`, whose core needs only NumPy.

## Start in 60 seconds

```bash
git clone https://github.com/ktwyw/melt-printing.git
cd melt-printing
pip install -e ".[book]"
jupyter lab notebooks/part1_hotend/01_force.ipynb
```

Or read the executed notebooks on the [book site](https://ktwyw.github.io/melt-printing).

## Status

Complete: all ten chapters are written, executed and checked, with executed solutions to the exercises (release 1.0.0). Chapters 1–9 build and check one model each; Chapter 10 tests them against measurements published by others.

## Why this book?

Printing is usually explained with rules of thumb: a maximum volumetric flow for a hot end, a temperature range for a filament, a cone angle that "works". Each rule hides a model and its assumptions. Here every chapter derives its model in full, computes it for one running example (a PLA filament 1.75 mm in diameter printed through a 0.4 mm nozzle) and checks it against a calculation that keeps what the model leaves out. The checks show where a model holds, by how much it errs and where it fails.

## What the checks show

<img src="docs/images/checks_ch01.png" width="720" alt="Convergence of the quadratures and the finite-volume solver; exact against lubrication pressure drop in a cone">

*Chapter 1 checks: convergence of the quadratures and of the finite-volume tube solver (left); exact against lubrication pressure drop in a cone (right).*

| Check | Model | Reference | Agreement |
|---|---|---|---|
| Ch. 1: tube flow rate | Simpson quadrature of the Rabinowitsch integral | closed-form power-law result; adaptive quadrature for Carreau–Yasuda | $2\times10^{-9}$ with 161 points; fourth order |
| Ch. 1: momentum equation | Rabinowitsch integral | finite-volume solution with the forward flow curve | $2.1\times10^{-5}$ with 320 cells; second order |
| Ch. 1: cone | lubrication estimate | exact Newtonian creeping flow in a cone | exact drop 1.4 % higher at 5°, 13 % at 15°, 3.29 times at 59° |
| Ch. 2: heating of the filament | Bessel series (Bessel functions from their integral representation) | finite volumes with Crank–Nicolson, perfect and imperfect contact | $6.1\times10^{-6}$ with 160 cells; second order |
| Ch. 2: short times | Bessel series | two-term short-time expansion of the mean temperature | $1.8\times10^{-7}$ at Fo = $10^{-4}$; error of order Fo$^{3/2}$ |
| Ch. 3: melt film | slit flow and film pressure for any melt | closed-form slit flow; exact pressure under a Newtonian film | $1.7\times10^{-10}$; $1.2\times10^{-6}$ with 401 points, second order |
| Ch. 3: melting limit | contact-melting force | capillary force of a fully melted filament | continuous across the limit (3.782 and 3.789 N) |
| Ch. 4: buckling of the filament | Euler load, three end conditions | finite-difference eigenvalue problem for the column | $2.1\times10^{-5}$ or better with 400 intervals; second order; exact mode shapes |
| Ch. 4: force limit | Illinois root search on $\ln F$ | `brentq` on $F$ | $4.7\times10^{-7}$ |
| Ch. 5: radial squeeze flow | slit law integrated in $\ln r$ | Stefan's squeeze film, Newtonian and power law | $3\times10^{-5}$ with 801 points; second order |
| Ch. 5: moving nozzle | radial bound on the back pressure | two-dimensional lubrication with a dry layer ahead (Elrod's partly filled cells) | within 0.7 % for $\Lambda \le 1.1$; 2.6 times too high at $\Lambda = 3.9$ |
| Ch. 6: drawing a free strand | Runge–Kutta integration with shooting on the tension | exact isothermal Newtonian (Matovich and Pearson) and power-law strands | $8\times10^{-11}$ with 400 steps; fourth order |
| Ch. 7: a layer laid on a layer | two-dimensional finite volumes (Crank–Nicolson) | exact image solution | 0.0011 K with 40 cells across the layer; second order |
| Ch. 7: a road cooled by air | lumped cooling | two-dimensional finite volumes | 0.24 K at Bi = 0.011; 18 K at Bi = 0.53 |
| Ch. 8: healing of an interface | quarter-power law with an equivalent time | Monte Carlo of minor chains sliding along their tubes | quarter power with prefactor 0.839; equivalent time confirmed to $3\times10^{-4}$ |
| Ch. 9: warping | Timoshenko's bilayer, superposed layer by layer | plane-stress finite elements, all layers at once and layer by layer | 0.24 % over nine bilayers; 0.32 % layer by layer; second order |
| Ch. 10: pressure in a nozzle | Chapter 1 with a Cross-WLF flow curve fitted to rotational data | 108 pressures measured in a printer nozzle (Coogan and Kazmer 2019) | medians 0.91–1.20 for the standard tip; two tip lengths: PC inelastic, HIPS entrance pressure 3.32–4.15 times the lubrication cone |
| Ch. 10: the fastest feed | force chain of Chapters 1–4 | failure feed velocities of ABS and PLA (Mackay et al. 2017), digitized | force at failure 0.20–0.39 of the measured slip force: the shape of the curve, not its level |
| Ch. 10: the weld | conduction of Chapter 7, healing of Chapter 8 | weld temperatures, weld times and tear energies of ABS (Seppala et al. 2017), digitized | weld time 2.20–4.08 times too long for a thin wall; tear energy saturates at about 70 % of the bulk |

## Physics in motion

<p align="center">
<img src="docs/images/nozzle_squeeze.gif" width="820" alt="2D Hele-Shaw pressure field under a moving nozzle face and back-pressure drop above Lambda = 1">
</p>

*Part II (Chapter 5): 2D Hele-Shaw lubrication under a moving nozzle face (gap 0.10 mm, 5 mm³/s). Above Λ = πvhR<sub>t</sub>/Q = 1, a dry crescent opens ahead of the orifice and the back pressure breaks away from the stationary radial bound (`scripts/make_animations.py`).*

<p align="center">
<img src="docs/images/road_welding.gif" width="820" alt="2D finite-volume cooling of a single PLA road on a 60 °C layer coupled to interface temperature and interlayer weld healing">
</p>

*Part III (Chapters 7–8): 2D Crank–Nicolson cooling of a 210 °C PLA road laid on a 60 °C layer in still air (h<sub>c</sub> = 20 W/m²K). Lateral heat loss quenches the interface faster than a 1D layer, freezing reptation mid-weld at D<sub>h</sub> = 0.37 (`scripts/make_animations.py`).*

## Gallery

| | |
|---|---|
| <img src="docs/images/ch01_flow_curve.png" width="400"> | <img src="docs/images/ch01_force.png" width="400"> |
| Ch. 1: flow curve and velocity profile in the nozzle | Ch. 1: force on the filament |
| <img src="docs/images/ch02_heating.png" width="400"> | <img src="docs/images/ch02_melting_limit.png" width="400"> |
| Ch. 2: how the filament heats in the block | Ch. 2: the melting limit, and what a poor contact costs |
| <img src="docs/images/ch03_force_wall.png" width="400"> | <img src="docs/images/checks_ch03.png" width="400"> |
| Ch. 3: the wall of force above the melting limit | Ch. 3: checks |
| <img src="docs/images/ch04_force_buckling.png" width="400"> | <img src="docs/images/ch04_speed_map.png" width="400"> |
| Ch. 4: the force against the grip of the gear and the Euler load | Ch. 4: the speed map for PLA and TPU |
| <img src="docs/images/ch05_back_pressure.png" width="400"> | <img src="docs/images/checks_ch05.png" width="400"> |
| Ch. 5: back pressure and force as the nozzle approaches the layer | Ch. 5: the melt under a moving nozzle, against the radial bound |
| <img src="docs/images/ch06_swell.png" width="400"> | <img src="docs/images/ch06_drawing.png" width="400"> |
| Ch. 6: swell of the strand and the draw ratio of a free strand | Ch. 6: drawing a bridge strand, with and without cooling |
| <img src="docs/images/ch07_layer.png" width="400"> | <img src="docs/images/ch07_single_road.png" width="400"> |
| Ch. 7: the interface of a layer laid on a layer | Ch. 7: a single road cools faster than a whole layer |
| <img src="docs/images/ch08_healing.png" width="400"> | <img src="docs/images/checks_ch08.png" width="400"> |
| Ch. 8: how far the interface heals, against the temperature of the layer below | Ch. 8: the healing law against a Monte Carlo of minor chains |
| <img src="docs/images/ch09_bilayer.png" width="400"> | <img src="docs/images/ch09_warp.png" width="400"> |
| Ch. 9: Timoshenko's bilayer and the curvature built layer by layer | Ch. 9: how far a strip curls, and the stresses at its free end |
| <img src="docs/images/ch10_nozzle.png" width="400"> | <img src="docs/images/ch10_feed.png" width="400"> |
| Ch. 10: the pressure measured in a nozzle against Chapter 1 | Ch. 10: the fastest feed of a hot end against the force chain of Chapters 1–4 |

## Installation

Python 3.10 or later.

```bash
pip install -e .            # the package alone (NumPy)
pip install -e ".[book]"    # plus SciPy, Matplotlib, pandas and Jupyter for the notebooks
pip install -e ".[test]"    # plus pytest for the tests
pytest -q
```

## Quick start

```python
from meltprint import CarreauYasuda, Nozzle

pla = CarreauYasuda(eta0=2000.0, lam=0.03, n=0.30, a=0.6, T_ref=210.0, E_R=10000.0)   # assumed PLA
nozzle = Nozzle(D=0.4e-3, L=0.6e-3, R0=1.0e-3, beta_deg=59.0)
F = nozzle.force(5e-9, pla, T=210.0)            # 5 mm3/s, 1.75 mm filament
print(f"force on the filament: {F:.2f} N")      # 2.69 N
```

## What's inside

**Part I — The hot end**

| Chapter | Topics | Checked against |
|---|---|---|
| [1. How much force does it take to print?](notebooks/part1_hotend/01_force.ipynb) | Carreau–Yasuda melt with an Arrhenius shift; Rabinowitsch integral; capillary and cone; lubrication estimate; force on the filament against flow, nozzle size and temperature | closed forms; adaptive quadrature; finite-volume tube solver; exact creeping flow in a cone |
| [2. How fast can the hot end melt the filament?](notebooks/part1_hotend/02_melting.ipynb) | conduction into a moving rod; Bessel series; the melting limit $\pi\alpha L/\mathrm{Fo}^*$; heated length and block temperature; contact conductance and Biot number | finite volumes (Crank–Nicolson); short-time expansion |
| [3. What happens when melting and flow overlap?](notebooks/part1_hotend/03_contact.ipynb) | the cold core above the melting limit; close-contact melting against the bottom wall; slit flow of the melt film; the steep rise of the force | closed-form slit flow; exact Newtonian film; continuity at the melting limit |
| [4. Which limit sets the print speed?](notebooks/part1_hotend/04_speed.ipynb) | the filament as a column; Euler load against the grip of the gear; melting, slip and buckling limits; the speed map for PLA and TPU; the $E/\eta_a$ criterion | finite-difference buckling for three end conditions; independent root search |

**Part II — The road**

| Chapter | Topics | Checked against |
|---|---|---|
| [5. How close can the nozzle be to the layer below?](notebooks/part2_road/05_road.ipynb) | the cross-section of the road; squeeze flow under the nozzle face (Hele-Shaw); the dry layer ahead of a moving nozzle; back pressure and the force on the filament against the gap | Stefan's squeeze film; two-dimensional lubrication with partly filled cells |
| [6. How much does the strand swell, and how far can it be drawn?](notebooks/part2_road/06_strand.ipynb) | Tanner's swell with a recoverable shear from one relaxation time; the thin-filament equations of a free strand; tension and cooling of a bridge strand | exact isothermal Newtonian and power-law strands |
| [7. How fast does a road cool?](notebooks/part2_road/07_cooling.ipynb) | contact temperature and effusivity; the image solution for a layer laid on a layer; a single road in two dimensions; lumped cooling and the Biot number | image solution and lumped cooling against two-dimensional finite volumes |

**Part III — The printed part**

| Chapter | Topics | Checked against |
|---|---|---|
| [8. How well do the layers weld?](notebooks/part3_part/08_welding.ipynb) | reptation and minor chains; the quarter-power healing law; the WLF shift near the glass transition; healing along the interface histories of Chapter 7 | Monte Carlo of minor chains, at constant and at falling temperature |
| [9. Why do printed parts warp?](notebooks/part3_part/09_warping.ipynb) | the misfit of a layer frozen at the glass transition; Timoshenko's bimetallic strip; curvature built layer by layer; the moment to hold a part flat; stresses at the free ends | plane-stress finite elements, all layers at once and layer by layer |
| [10. Project: the book against three experiments](notebooks/part3_part/10_project.ipynb) | published measurements, transcribed and digitized; a Cross-WLF flow curve; the Bagley split of capillary and entrance pressure; the force chain at the fastest feed; the weld temperature, the equivalent weld time and the tear energy; the whole book recomputed for the running example | measurements of Coogan and Kazmer (2019), Mackay et al. (2017) and Seppala et al. (2017) |

Solutions: [Chapter 1](solutions/part1_hotend/01_solutions.ipynb) · [Chapter 2](solutions/part1_hotend/02_solutions.ipynb) · [Chapter 3](solutions/part1_hotend/03_solutions.ipynb) · [Chapter 4](solutions/part1_hotend/04_solutions.ipynb) · [Chapter 5](solutions/part2_road/05_solutions.ipynb) · [Chapter 6](solutions/part2_road/06_solutions.ipynb) · [Chapter 7](solutions/part2_road/07_solutions.ipynb) · [Chapter 8](solutions/part3_part/08_solutions.ipynb) · [Chapter 9](solutions/part3_part/09_solutions.ipynb) · [Chapter 10](solutions/part3_part/10_solutions.ipynb).

## The package

| Module | Purpose |
|---|---|
| `meltprint.rheology` | power-law and Carreau–Yasuda melts with an Arrhenius temperature shift, and the Cross-WLF melt; inverse flow curve by Newton's method |
| `meltprint.nozzle` | flow rate, wall stress, pressure drop and velocity in a tube for any melt (Rabinowitsch integral) and in closed form for a power law; cone drop in the lubrication approximation; the `Nozzle` and the force on the filament |
| `meltprint.heating` | heating of a filament in the hot end: Bessel functions and their zeros (NumPy only), roots for a contact conductance, the series `Rod`, the melting limit (axis or area-mean criterion) and the cup temperature |
| `meltprint.contact` | contact melting at the bottom of the hot end: slit flow for any melt, the cold core, the film thickness, the film pressure and the force on the filament |
| `meltprint.speed` | the limits on the print speed: `Filament`, `HotEnd`, `Drive`, the Euler load, the force needed, the melting and force limits (`flow_limits`) and the travel speed |
| `meltprint.road` | the road and the melt under the nozzle face: road cross-section and width, radial squeeze flow for any melt, back pressure, force on the face, Stefan's squeeze film |
| `meltprint.strand` | swell and drawing of the strand: Tanner's swell, recoverable shear, the thin-filament equations with cooling (Runge–Kutta and shooting), closed forms for isothermal strands |
| `meltprint.cooling` | cooling of a road: effusivity and contact temperature, the image solution for a layer on a layer, lumped cooling, the time above a temperature |
| `meltprint.welding` | welding of layers: WLF shift, reptation time, isothermal and non-isothermal degree of healing |
| `meltprint.warping` | warping: misfit strain, Timoshenko's bilayer curvature, curvature built layer by layer, end rise and holding moment |
| `meltprint.reference` | adaptive quadrature of the Rabinowitsch integral; finite-volume tube solver; exact creeping flow of a Newtonian liquid in a cone; finite-volume heating of a rod (SciPy); finite-difference buckling of a column (NumPy); lubrication under a moving nozzle with a dry layer ahead; two-dimensional conduction in a road and the layer below; Monte Carlo of minor chains; plane-stress finite elements for a layered strip |
| `meltprint.plotting` | figure style: boxed axes, inward ticks, panel labels, and a 14-stop diverging colormap adapted from Josey et al., *Nature* 636, 635–639 (2024) |

## Repository layout

```
meltprint/                   the Python package
notebooks/part1_hotend/      executed chapter notebooks, Part I
notebooks/part2_road/        executed chapter notebooks, Part II
notebooks/part3_part/        executed chapter notebooks, Part III
solutions/                   executed solutions, by part
tests/                       pytest tests
data/                        published measurements used in Chapter 10, transcribed and digitized, with their sources
docs/                        introduction, notation, references, images
scripts/                     README gallery and physics animations
.github/workflows/           tests and book deployment
myst.yml                     Jupyter Book 2 configuration
```

## Suggested references

- R. B. Bird, R. C. Armstrong and O. Hassager, *Dynamics of Polymeric Liquids, Vol. 1: Fluid Mechanics*, 2nd edn (Wiley, 1987).
- Z. Tadmor and C. G. Gogos, *Principles of Polymer Processing*, 2nd edn (Wiley, 2006).

The original papers are listed in each chapter and in [docs/references.md](docs/references.md).

## Companion books

Other *Learning by Computing* books by the same author are on [github.com/ktwyw](https://github.com/ktwyw), among them [Coat-Hanger Sheet Dies](https://github.com/ktwyw/sheet-die-design), on extrusion through flat dies, [Dynamics of Polymeric Liquids](https://github.com/ktwyw/dpl) and [Engineering Transport](https://github.com/ktwyw/engtransport).

## Scope and limitations

- **Chapter 1.** Steady, fully developed, inelastic creeping flow with no slip at the wall; the melt parameters are assumed, not fitted to a filament; the melt is taken to be fully melted and at the block temperature; the cone drop is a lubrication estimate, too low for a drill-point cone (by a factor of 3.29 for a Newtonian liquid); entrance and elastic losses are left out.
- **Chapter 2.** The filament is a rigid rod until the end of the block, with constant properties, no latent heat and no axial conduction; melting is a sharp criterion on the axis temperature (170 °C, assumed); the contact between filament and wall is described by one conductance whose value is not known.
- **Chapter 3.** Steady contact melting on a flat bottom; the film is at one mean temperature, conducts heat linearly and has no viscous heating of its own (which Exercise 3 shows to be about twice the conduction at 11 mm³/s); the core comes from the solid-rod model of Chapter 2; the 40 N grip of the gear is assumed.
- **Chapter 4.** The filament is an elastic column with ideal clamped ends (the factor $K$ enters squared); the moduli and all TPU properties are assumed; the grip of the gear is taken as independent of the filament, and buckling within the clearance of a guide tube is left out.
- **Chapter 5.** The road is an obround; the melt under the face is at the block temperature (a colder layer raises the back pressure, Exercise 3); the shear-thinning squeeze flow is radial and is an upper bound, whose tightness is checked only for a Newtonian melt; the face is flat and parallel to the layer.
- **Chapter 6.** Tanner's swell is for a long tube and fully developed flow; the recoverable shear comes from one assumed relaxation time; the drawn strand is inelastic, with the temperature uniform over its section and an assumed heat transfer coefficient; inertia, gravity along the strand and surface tension are left out.
- **Chapter 7.** Constant thermal properties and no heat of crystallization; perfect contact between the road and the layer below; the layer below at one uniform temperature, which is assumed and is the largest single influence; the road taken as a rectangle laid at the block temperature.
- **Chapter 8.** The reptation time at 210 °C, the glass transition and the WLF constants are assumed; full contact is taken as immediate; strength is taken as proportional to the depth of interpenetration; crystallization, which can arrest healing in PLA, is left out.
- **Chapter 9.** Each layer is stress-free down to the glass transition and elastic below it, so stress relaxation, which reduces warping, is left out; the part below is at one temperature; the bed is either absent or rigid; the expansion coefficient is assumed.
- **Chapter 10.** The measurements are taken from the papers: tables transcribed, figures digitized (to about ±0.05 mm/s and ±2 °C); the entry temperature of the filament and the thermal properties of ABS are borrowed, and the weld time for full strength is fitted to part of the data; the force chain uses the mean temperature of the melt, and the weld is computed in one dimension, which a wall one road wide does not satisfy.

## Roadmap

- **Part I — The hot end:** Chapters 1–4 complete.
- **Part II — The road:** Chapters 5–7 complete.
- **Part III — The printed part:** Chapters 8–10 complete.

## Author

**Yanwei Wang** · Department of Chemical & Materials Engineering, Nazarbayev University
[yanwei.wang@nu.edu.kz](mailto:yanwei.wang@nu.edu.kz) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or its code, please cite it via [CITATION.cff](CITATION.cff) or:

```bibtex
@software{Wang2026meltprinting,
  author  = {Wang, Yanwei},
  title   = {Printing Molten Plastic --- Learning by Computing},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/ktwyw/melt-printing}
}
```

## License

- **Code** (`meltprint/`, `tests/`, `scripts/`): MIT ([LICENSE](LICENSE))
- **Text, figures, and notebook outputs**: CC BY 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)); third-party measurements in `data/` remain under the conditions of their original sources (see [DATA_LICENSE.md](DATA_LICENSE.md))
