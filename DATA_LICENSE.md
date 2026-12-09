# Licence for text, figures and notebook outputs

The text of the notebooks, the figures and all notebook outputs in this repository are
licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0):
<https://creativecommons.org/licenses/by/4.0/>.

You may share and adapt them for any purpose, provided you give appropriate credit
(see `CITATION.cff`), link to the licence and indicate whether changes were made.

The Python code (the `meltprint` package, the tests and the scripts) is licensed
separately under the MIT licence (see `LICENSE`).

## Data

Chapters 1–9 contain no measured data: the melt, printer and nozzle parameters are assumed
(and labelled as such where they are used) or computed in the notebooks.

Chapter 10 uses published measurements, kept in `data/`. They are third-party data, used under
the conditions of their original sources, and anyone who reuses them should cite the original papers:

- `coogan2019_nozzle_pressure.csv`, `coogan2019_viscosity.csv`: transcribed from the supplementary
  material of T. J. Coogan and D. O. Kazmer, *Journal of Rheology* 63, 141–155 (2019),
  doi:10.1122/1.5054648, an article published under CC BY 4.0.
- `mackay2017_failure_feed_velocity.csv`: digitized from Fig. 3 of M. E. Mackay et al., *Journal of
  Rheology* 61, 229–236 (2017), doi:10.1122/1.4973852.
- `seppala2017_weld_temperature.csv`, `seppala2017_weld_time_tear_energy.csv`: digitized from Figs. 2b,
  5 and 8 of J. E. Seppala et al., *Soft Matter* 13, 6761–6769 (2017), doi:10.1039/C7SM00950J.

Each file states in its header where its numbers come from and how they were read.
