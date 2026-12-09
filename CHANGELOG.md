# Changelog

## 1.0.0 — 2026-12-09

The book is complete: ten chapters in three parts, each with executed solutions.

- Chapter 10, *Project: the book against three experiments*: the models of the book tested against measurements published by others. The pressure measured inside a printer nozzle (Coogan and Kazmer 2019) against Chapter 1, with a Cross-WLF flow curve refitted to their rotational data: within about 20 % for the standard tip, but two tip lengths, corrected for the slightly hotter melt in the longer tip, show that PC behaves like an inelastic liquid (capillary within 20 %, entrance pressure at or below the exact Newtonian cone drop), while HIPS has a capillary wall stress about two-thirds of the prediction and an entrance pressure 3.32–4.15 times the lubrication cone drop. The fastest feed of a hot end (Mackay et al. 2017) against the melting limit of Chapter 2 and the force chain of Chapters 1–4: at every measured failure the force chain gives 0.20–0.39 of the measured slip force, so it has the shape of the failure curve but misses two-thirds of the force; the measured entrance factor raises the median to 0.44. The weld temperature, weld time and tear energy of ABS walls (Seppala et al. 2017) against Chapters 7 and 8: the one-dimensional conduction overestimates the weld time of a thin wall by a factor of 2.20–4.08, and the tear energy grows as the square root of the weld time but saturates at about 70 % of the bulk. Checks of the transcribed and digitized data, and the headline number of every chapter recomputed from the final package (within 0.37 %). Executed solutions to the four exercises.
- Data: new folder `data/` with the published measurements used in Chapter 10, transcribed from tables or digitized from figures, each file with its source; `DATA_LICENSE.md` describes them.
- Package: `rheology.CrossWLF`; `heating.melting_limit` takes a criterion on the axis or on the area-mean temperature (`Rod.fourier_for_mean`).
- Chapter 9: link to Chapter 10.
- Release review: every chapter and solution notebook re-executed against the final package with identical outputs; tests run in fresh environments on Python 3.10 and 3.13 and all code parsed with Python 3.10; the test workflow also runs pyflakes, as in the companion books; the `rheology` module description names the Cross-WLF model; Chapter 10 labels the assumed air cooling of its weld model.
- Code review: `heating.melting_limit` refuses an unknown criterion and a melting temperature outside the range of the problem; `Rod.fourier_for_centre` and `Rod.fourier_for_mean` refuse a target that cannot be reached instead of returning the end of the bracket; `contact.core_state` returns the unmelted state when no part of the rod has melted (possible only at finite Biot number); `nozzle.wall_stress` returns zero at zero flow; tests for each. In Chapter 10, the two-tip (Bagley) separation now corrects the longer tip to the melt temperature of the shorter one (without it, PC would look as elastic as HIPS), and the weld time of Chapter 7 is integrated over the same window as the digitized measurement, from 0.04 s. The erratum to Mackay et al. (2017), which corrects the glass transitions of their Table III (not used in the book), is cited with the paper. A formula in the solutions of Chapter 2 that did not render (a dollar sign after a space) is fixed.

## 0.9.0 — 2026-12-09

- Chapter 9, *Why do printed parts warp?*: the misfit strain of a layer that freezes at the glass transition onto a colder part; Timoshenko's curvature of a bimetallic strip; the curvature of a free strip built layer by layer, which saturates at 2.657 times the misfit over the layer height; the end rise of a strip and the moment needed to hold it flat, which grows as the cube of the height; the effect of the temperature of the part below. Checked against plane-stress finite elements, with all layers present and with layers added one at a time (second order; 0.24 % over nine bilayers, 0.32 % layer by layer), which also show the stress concentration at the free ends. Executed solutions to the four exercises.
- Package: new module `warping` (`misfit_strain`, `bilayer_curvature`, `layered_curvature`, `warp_deflection`, `holding_moment`); `reference.strip_fe`.
- Chapter 8: link to Chapter 9.

## 0.8.0 — 2026-12-09

Part III, *The printed part*, begins.

- Chapter 8, *How well do the layers weld?*: healing of the interface between layers by reptation; the quarter-power law of Wool and O'Connor; the reptation time near the glass transition from the WLF equation, against the Arrhenius shift of the hot end; the degree of healing along the interface histories of Chapter 7 through the healing integral, for a whole layer and a single road and for layers below from 25 to 90 °C. Checked against a Monte Carlo simulation of minor chains sliding along their tubes, which reproduces the quarter power with a prefactor of 0.839, approaches full healing smoothly and confirms the equivalent time under a falling temperature. Executed solutions to the four exercises.
- Package: new module `welding` (`wlf_shift`, `reptation_time`, `healing_isothermal`, `healing_integral`, `healing`); `reference.minor_chain_healing`.
- Chapter 7: link to Chapter 8.

## 0.7.0 — 2026-12-09

Part II, *The road*, is complete.

- Chapter 7, *How fast does a road cool?*: the contact temperature of a road and the layer below from their effusivities; the exact interface temperature of a layer laid on a layer with an insulated top, by the method of images, and the time it stays above a given temperature, which grows as the square of the layer height; a single road in two dimensions, which cools two to four times faster than a whole layer; lumped cooling by air and the Biot number. Checked against a two-dimensional finite-volume solution (Crank–Nicolson with a Rannacher start), which reproduces the image solution at second order and the lumped model within an error that grows with the Biot number. Executed solutions to the four exercises.
- Package: new module `cooling` (`effusivity`, `contact_temperature`, `layer_profile`, `layer_interface`, `lumped_cooling`, `time_above`); `reference.road_conduction_fv`.
- Chapter 6: link to Chapter 7.

## 0.6.0 — 2026-12-09

- Chapter 6, *How much does the strand swell, and how far can it be drawn?*: the swell of the strand leaving the orifice from Tanner's equation, with the recoverable shear estimated from one relaxation time; the speed of the swollen strand and the draw ratio of a free strand; the thin-filament equations of a strand drawn under constant tension, for any generalized Newtonian melt in uniaxial extension, with cooling in air; the tension and shape of a bridge strand. Checked against the exact isothermal Newtonian strand of Matovich and Pearson and the corresponding power-law strand (fourth order; the shooting recovers the exact tensions). Executed solutions to the four exercises.
- Package: new module `strand` (`tanner_swell`, `recoverable_shear`, `swell_ratio`, `integrate_strand`, `draw_strand`, `draw_newtonian`, `draw_power_law`).
- Chapter 5: link to Chapter 6.

## 0.5.0 — 2026-12-09

Part II, *The road*, begins.

- Chapter 5, *How close can the nozzle be to the layer below?*: the cross-section of the road from the volume balance and its width for an obround shape; the squeeze flow of the melt under the flat face of the nozzle as Hele-Shaw flow, whose pressure for a Newtonian melt filling the face does not depend on the travel speed; the dry layer ahead of a moving nozzle and the parameter $\Lambda = \pi v h R_t/Q$ that decides whether the radial result is exact or an upper bound; the back pressure of the shear-thinning melt and the gap at which the gear slips. Checked against Stefan's squeeze film (Newtonian and power law, second order) and a two-dimensional lubrication solution with partly filled cells in the manner of Elrod's cavitation algorithm. Executed solutions to the four exercises.
- Package: new module `road` (road cross-section and width, `radial_pressure`, `squeeze_pressure`, `back_pressure`, `face_force`, closed forms); `reference.hele_shaw_nozzle`.
- Chapter 4: link to Chapter 5.

## 0.4.0 — 2026-12-09

Part I, *The hot end*, is complete.

- Chapter 4, *Which limit sets the print speed?*: the filament between the gear and the hot end as an Euler column; the force the drive can deliver as the smaller of the grip of the gear and the Euler load; the largest usable flow as the smaller of the melting limit and the flow at which the force reaches that value; a speed map against block temperature for a stiff filament (PLA, melting binds) and a flexible one (TPU, buckling binds unless the free length is short); the criterion $E/\eta_a$ of Venkataraman et al. (2000) derived from the Euler load. Checked against a finite-difference solution of the buckling problem for three end conditions (second order; exact mode shapes) and an independent root search. Executed solutions to the four exercises.
- Package: new module `speed` (`Filament`, `HotEnd`, `Drive`, `Limits`, `euler_load`, `push_force`, `flow_limits`, `print_speed`); `reference.buckling_load_fd`.
- Chapter 3: link to Chapter 4.

## 0.3.0 — 2026-12-09

- Chapter 3, *What happens when melting and flow overlap?*: above the melting limit a cold core reaches the bottom of the bore and melts by close contact against the hot wall; the film thickness from a heat balance; all the melt squeezed through the film to the orifice (slit flow of any melt); the force on the filament, which rises steeply above the melting limit and reaches an assumed gear grip of 40 N at 1.45–1.55 times the limit. Checked against the closed-form slit flow, the exact pressure under a Newtonian film (second order) and continuity with the capillary force at the melting limit. Executed solutions to the four exercises.
- Package: new module `contact` (slit flow for any melt, `core_state`, `film_thickness`, `film_pressure`, `contact_force`, `film_force_newtonian`).
- Fixed: the package now imports the `heating` functions it lists in `__all__` (they were listed but not imported in 0.2.0); a test checks every exported name.
- Chapter 2: link to Chapter 3.

## 0.2.0 — 2026-12-09

- Chapter 2, *How fast can the hot end melt the filament?*: conduction into a filament moving as a rigid rod through the heated block; Bessel-series solutions for the axis and mean temperatures; the melting limit $Q = \pi\alpha L/\mathrm{Fo}^*$, independent of the filament radius for perfect contact and proportional to the heated length; the effect of a contact conductance (Biot number). Checked against finite volumes with Crank–Nicolson time stepping (second order, with and without contact resistance) and the two-term short-time expansion of the mean temperature. Executed solutions to the four exercises.
- Package: new module `heating` (Bessel functions from their integral representation and their zeros with NumPy alone, roots for a contact conductance, `Rod`, `melting_limit`, `cup_temperature`); `reference.rod_fv`.
- Chapter 1: link to Chapter 2.

## 0.1.0 — 2026-12-08

First chapter.

- Chapter 1, *How much force does it take to print?*: creeping flow of a shear-thinning PLA melt (Carreau–Yasuda with an Arrhenius shift) through the cone and capillary of a 0.4 mm nozzle; the Rabinowitsch integral for any melt and closed forms for a power law; the lubrication estimate of the cone; the force on the filament against flow rate, nozzle size and block temperature. Checked against closed forms and adaptive quadrature (fourth order), a finite-volume solution of the momentum equation (second order), and the exact creeping flow of a Newtonian liquid in a cone, which shows that the lubrication estimate is 3.29 times too low in a 59° drill-point cone. Executed solutions to the four exercises.
- Package `meltprint`: `rheology` (power law and Carreau–Yasuda melts with an Arrhenius shift), `nozzle` (tube and cone flow, the `Nozzle`), `reference` (adaptive quadrature, finite-volume tube solver, exact conical sink flow) and `plotting`.
